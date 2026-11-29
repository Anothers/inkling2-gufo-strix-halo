#!/usr/bin/env node
/**
 * inkling2_openai_bridge.mjs — Lightweight OpenAI-Compatible Gateway Bridge for Gufo + Inkling-2-Mini (DFlash2)
 *
 * Key capabilities:
 * 1. Tool Schema Alphabetical Key Sorting: Gufo's constrained JSON grammar locks object property order to
 *    schema insertion order, whereas Inkling-2-Mini emits tool JSON keys alphabetically. Recursively sorts
 *    `properties` keys to prevent optional tool arguments from being masked out.
 * 2. Tiered Micro-Thinking Budgets: Injects optimal `reasoning_budget_tokens` (`minimal=200`, `low=360`,
 *    `medium=1200`) when the client specifies `reasoning_effort` without an explicit token budget.
 * 3. Optimal Default Sampling (`temp=0.2, top_p=0.95`): When an Agent harness (such as DSH) omits `temperature`,
 *    injects `0.2 / 0.95` to hit Native DFlash2's W=4 `VerifyTreeSampled` + GPU `CompactSample` fast-path while
 *    preventing high-temperature syntax slips. Explicit caller `temperature` / `top_p` values are preserved 100%.
 * 4. Short Utility Call Fast-Path (`max_tokens <= 96`): Automatically sets `enable_thinking: false` on short
 *    auxiliary calls (e.g., 64-token session auto-title requests) so thinking tokens do not consume the answer budget.
 * 5. Optional WebP / Alpha Image Normalization (if `sharp` is installed): Converts non-PNG/JPEG data-URI images
 *    (such as alpha WebP) to flattened sRGB JPEG and downscales images exceeding `MAX_PIXELS` (default 1.6 MP).
 */

import http from 'node:http'
import fs from 'node:fs'
import { createRequire } from 'node:module'

let sharp = null
try {
  const req = process.env.SHARP_MODULE_PATH
    ? createRequire(process.env.SHARP_MODULE_PATH)
    : createRequire(import.meta.url)
  sharp = req('sharp')
} catch {
  // Optional: runs in pure JSON/SSE bridge mode when sharp is not installed
}

const PORT = Number(process.env.BRIDGE_PORT ?? 8082)
const HOST = process.env.BRIDGE_HOST ?? '127.0.0.1'
const UPSTREAM = (process.env.UPSTREAM ?? 'http://127.0.0.1:8081').replace(/\/$/, '')
const JPEG_QUALITY = Number(process.env.JPEG_QUALITY ?? 90)
const LOG_TARGET = process.env.LOG ?? '-'
const MAX_PIXELS = Number(process.env.MAX_PIXELS ?? 1600000)
const SERVED_MODEL = process.env.SERVED_MODEL ?? 'inkling-2-mini'
const ACCEPTED_MODELS = new Set(
  (process.env.ACCEPTED_MODELS ?? 'inkling-2-mini,qwen3.8-flash-next')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
)

const minimal_reasoning_budget = Number(process.env.MINIMAL_REASONING_BUDGET ?? 200)
const low_reasoning_budget = Number(process.env.LOW_REASONING_BUDGET ?? 360)
const medium_reasoning_budget = Number(process.env.MEDIUM_REASONING_BUDGET ?? 1200)
const default_temperature = Number(process.env.INKLING2_DEFAULT_TEMPERATURE ?? 0.2)
const default_top_p = Number(process.env.INKLING2_DEFAULT_TOP_P ?? 0.95)

const log = (msg) => {
  const line = `${new Date().toISOString()} ${msg}\n`
  if (LOG_TARGET === '-') process.stdout.write(line)
  else {
    try { fs.appendFileSync(LOG_TARGET, line) } catch { /* ignore log write errors */ }
  }
}

const PASSES = new Set(['image/png', 'image/jpeg', 'image/jpg'])

function parse_data_uri(url) {
  const m = /^data:([^;,]+)(;base64)?,(.*)$/s.exec(url ?? '')
  if (!m || !m[2]) return null
  return { media_type: m[1].toLowerCase(), data: Buffer.from(m[3], 'base64') }
}

async function to_jpeg(buf, max_side) {
  let img = sharp(buf, { failOn: 'error', limitInputPixels: false }).rotate()
  if (max_side) img = img.resize({ width: max_side.width, height: max_side.height, fit: 'inside' })
  const { data, info } = await img
    .toColourspace('srgb')
    .flatten({ background: '#ffffff' })
    .jpeg({ quality: JPEG_QUALITY, mozjpeg: true })
    .toBuffer({ resolveWithObject: true })
  return { data, info }
}

function sort_schema_properties(node) {
  if (!node || typeof node !== 'object') return false
  if (Array.isArray(node)) {
    let ch = false
    for (const item of node) if (sort_schema_properties(item)) ch = true
    return ch
  }
  let changed = false
  if (node.properties && typeof node.properties === 'object' && !Array.isArray(node.properties)) {
    const keys = Object.keys(node.properties)
    const sorted = [...keys].sort()
    if (keys.some((k, idx) => k !== sorted[idx])) {
      const rebuilt = {}
      for (const k of sorted) rebuilt[k] = node.properties[k]
      node.properties = rebuilt
      changed = true
    }
    for (const k of sorted) {
      if (sort_schema_properties(node.properties[k])) changed = true
    }
  }
  for (const sub of ['items', 'additionalProperties', 'not']) {
    if (node[sub] && typeof node[sub] === 'object') {
      if (sort_schema_properties(node[sub])) changed = true
    }
  }
  for (const arr_key of ['anyOf', 'oneOf', 'allOf', 'prefixItems']) {
    if (Array.isArray(node[arr_key])) {
      if (sort_schema_properties(node[arr_key])) changed = true
    }
  }
  for (const dict_key of ['$defs', 'definitions']) {
    if (node[dict_key] && typeof node[dict_key] === 'object') {
      for (const v of Object.values(node[dict_key])) {
        if (sort_schema_properties(v)) changed = true
      }
    }
  }
  return changed
}

function apply_default_sampling_and_short_utility_guard(payload) {
  if (!Array.isArray(payload.messages)) return false
  let changed = false
  if (payload.temperature === undefined && Number.isFinite(default_temperature) && default_temperature >= 0) {
    payload.temperature = default_temperature
    changed = true
  }
  if (payload.top_p === undefined && typeof payload.temperature === 'number' && payload.temperature > 0 &&
      Number.isFinite(default_top_p) && default_top_p > 0 && default_top_p <= 1) {
    payload.top_p = default_top_p
    changed = true
  }
  if (typeof payload.max_tokens === 'number' && payload.max_tokens > 0 && payload.max_tokens <= 96 &&
      payload.reasoning_budget_tokens == null && payload.thinking_budget_tokens == null) {
    const kwargs = (payload.chat_template_kwargs && typeof payload.chat_template_kwargs === 'object' && !Array.isArray(payload.chat_template_kwargs))
      ? { ...payload.chat_template_kwargs }
      : {}
    if (kwargs.enable_thinking !== false) {
      kwargs.enable_thinking = false
      delete kwargs.reasoning_effort
      payload.chat_template_kwargs = kwargs
      delete payload.reasoning_effort
      changed = true
    }
  }
  return changed
}

function apply_default_reasoning_budget(payload) {
  if (!Array.isArray(payload.messages)) return false
  if (payload.reasoning_budget_tokens != null || payload.thinking_budget_tokens != null) return false

  const kwargs = (payload.chat_template_kwargs && typeof payload.chat_template_kwargs === 'object' && !Array.isArray(payload.chat_template_kwargs))
    ? payload.chat_template_kwargs
    : null
  const thinking_mode = String(kwargs?.thinking_mode ?? '').toLowerCase()
  const reasoning_mode = String(payload.reasoning_mode ?? '').toLowerCase()
  if (kwargs?.enable_thinking === false ||
      ['chat', 'off', 'none'].includes(thinking_mode) ||
      payload.thinking?.type === 'disabled' ||
      payload.reasoning?.enabled === false ||
      reasoning_mode === 'disabled') {
    return false
  }

  const raw_effort = payload.reasoning_effort ?? kwargs?.reasoning_effort
  if (typeof raw_effort !== 'string') return false
  const effort = raw_effort.trim().toLowerCase()

  const budget_map = {
    minimal: minimal_reasoning_budget,
    low: low_reasoning_budget,
    medium: medium_reasoning_budget,
  }
  const target_budget = budget_map[effort]
  if (Number.isFinite(target_budget) && target_budget > 0) {
    payload.reasoning_budget_tokens = Math.floor(target_budget)
    log(`default_budget: reasoning_effort=${effort} -> reasoning_budget_tokens=${payload.reasoning_budget_tokens}`)
    return true
  }
  return false
}

async function rewrite_body(raw) {
  let payload
  try { payload = JSON.parse(raw) } catch { return [raw, 0] }
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) return [raw, 0]

  let mutated = false
  if (SERVED_MODEL && (payload.messages !== undefined || payload.prompt !== undefined || payload.input !== undefined)
      && !ACCEPTED_MODELS.has(payload.model)) {
    payload.model = SERVED_MODEL
    mutated = true
  }
  if (Array.isArray(payload.tools)) {
    for (const tool of payload.tools) {
      const params = tool?.function?.parameters ?? tool?.parameters
      if (params && sort_schema_properties(params)) mutated = true
    }
  }
  if (apply_default_sampling_and_short_utility_guard(payload)) mutated = true
  if (apply_default_reasoning_budget(payload)) mutated = true
  if (!Array.isArray(payload.messages) || !sharp) {
    return mutated ? [Buffer.from(JSON.stringify(payload)), 0] : [raw, 0]
  }

  let converted = 0
  for (const message of payload.messages) {
    const parts = Array.isArray(message.content) ? message.content : null
    if (!parts) continue
    for (const part of parts) {
      const url = part?.image_url?.url
      if (typeof url !== 'string') continue
      const parsed = parse_data_uri(url)
      if (!parsed) continue
      let max_side = null
      try {
        const meta = await sharp(parsed.data, { limitInputPixels: false }).metadata()
        const w = meta.width ?? 0, h = meta.height ?? 0
        if (MAX_PIXELS > 0 && w * h > MAX_PIXELS) {
          const s = Math.sqrt(MAX_PIXELS / (w * h))
          max_side = { width: Math.floor(w * s), height: Math.floor(h * s) }
        }
      } catch { /* ignore metadata probe failure */ }
      if (PASSES.has(parsed.media_type) && !max_side) continue
      try {
        const { data } = await to_jpeg(parsed.data, max_side)
        part.image_url.url = `data:image/jpeg;base64,${data.toString('base64')}`
        converted += 1
      } catch (err) {
        log(`image_convert_skipped: ${parsed.media_type} — ${err.message}`)
      }
    }
  }
  return converted || mutated ? [Buffer.from(JSON.stringify(payload)), converted] : [raw, 0]
}

const HOP_BY_HOP = new Set(['connection', 'keep-alive', 'transfer-encoding', 'content-length', 'content-encoding'])

const server = http.createServer(async (req, res) => {
  const chunks = []
  for await (const chunk of req) chunks.push(chunk)
  let body = chunks.length ? Buffer.concat(chunks) : undefined

  const type = String(req.headers['content-type'] ?? '')
  if (body && type.includes('application/json')) {
    const [next] = await rewrite_body(body)
    body = next
  }

  const headers = {}
  for (const [k, v] of Object.entries(req.headers)) {
    if (HOP_BY_HOP.has(k.toLowerCase()) || k.toLowerCase() === 'host') continue
    if (v !== undefined) headers[k] = v
  }
  if (body) headers['content-length'] = String(body.length)

  let upstream
  try {
    upstream = await fetch(UPSTREAM + req.url, {
      method: req.method,
      headers,
      body: req.method === 'GET' || req.method === 'HEAD' ? undefined : body,
      duplex: 'half',
    })
  } catch (error) {
    res.writeHead(502, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ error: { code: 502, message: `bridge upstream failed: ${error.message}`, type: 'bridge_error' } }))
    return
  }

  const out_headers = {}
  upstream.headers.forEach((v, k) => { if (!HOP_BY_HOP.has(k.toLowerCase())) out_headers[k] = v })
  res.writeHead(upstream.status, out_headers)

  if (!upstream.body) { res.end(); return }
  try {
    for await (const chunk of upstream.body) res.write(chunk)
  } catch (error) {
    log(`upstream_stream_interrupted: ${error.message}`)
  }
  res.end()
})

server.requestTimeout = 0
server.headersTimeout = 0
server.keepAliveTimeout = 120000

server.listen(PORT, HOST, () => log(`inkling2_openai_bridge listening on http://${HOST}:${PORT} -> ${UPSTREAM} (sharp=${Boolean(sharp)})`))
