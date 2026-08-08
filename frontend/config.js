/**
 * frontend/config.js
 *
 * Purpose
 * -------
 * Single place the frontend's backend URL is configured, so it never has to
 * guess based on which port served the page (review item #1 — the original
 * bug was Live Server on :5500 posting to itself instead of uvicorn on
 * :8000). Load this BEFORE app.js.
 *
 * How to override
 * ----------------
 * Copy this file to config.local.js (gitignored) and edit API_BASE_URL, or
 * define window.NOKIA_MELODY_CONFIG before this script loads, e.g.:
 *
 *   <script>window.NOKIA_MELODY_CONFIG = { API_BASE_URL: "https://api.example.com" };</script>
 *   <script src="config.js"></script>
 *
 * Public API
 * ----------
 * - window.NOKIA_MELODY_CONFIG.API_BASE_URL : string, base URL the frontend calls
 */

window.NOKIA_MELODY_CONFIG = Object.assign(
  { API_BASE_URL: "http://127.0.0.1:8000" },
  window.NOKIA_MELODY_CONFIG || {}
);
