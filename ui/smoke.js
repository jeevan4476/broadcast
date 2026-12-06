"use strict";

function parseSmokeMode(value) {
  if (value === undefined || value === null) return null;
  const v = String(value).trim();
  if (v === "" || v === "0" || v === "false") return null;
  if (v === "1" || v === "true") return "smoke";
  if (v === "reconnect") return "reconnect";
  throw new Error(`unknown NVB_UI_SMOKE mode: ${v}`);
}

function singleLine(value) {
  return String(value || "").replace(/\s+/g, " ").trim();
}

function formatSmokeOk(url) {
  return `UI_SMOKE_OK ${singleLine(url)}`;
}

function formatSmokeFail(reason) {
  const detail =
    reason && reason.message ? reason.message : reason;
  return `UI_SMOKE_FAIL ${singleLine(detail) || "unknown error"}`;
}

function formatReconnectOk(url) {
  return `UI_RECONNECT_OK ${singleLine(url)}`;
}

function formatSmokeOrigin(origin) {
  return `UI_SMOKE_ORIGIN ${singleLine(origin) || "unknown"}`;
}

module.exports = {
  parseSmokeMode,
  formatSmokeOk,
  formatSmokeFail,
  formatSmokeOrigin,
  formatReconnectOk,
};
