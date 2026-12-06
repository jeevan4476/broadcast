"use strict";

const { describe, expect, test } = require("bun:test");
const fs = require("node:fs");
const path = require("node:path");
const {
  parseSmokeMode,
  formatSmokeOk,
  formatSmokeFail,
  formatSmokeOrigin,
  formatReconnectOk,
} = require("../ui/smoke");

describe("NVB_UI_SMOKE parsing", () => {
  test("unset / empty / disabled values mean normal behaviour", () => {
    expect(parseSmokeMode(undefined)).toBeNull();
    expect(parseSmokeMode(null)).toBeNull();
    expect(parseSmokeMode("")).toBeNull();
    expect(parseSmokeMode("0")).toBeNull();
    expect(parseSmokeMode("false")).toBeNull();
  });

  test("'1' and 'true' select the plain smoke mode", () => {
    expect(parseSmokeMode("1")).toBe("smoke");
    expect(parseSmokeMode("true")).toBe("smoke");
  });

  test("'reconnect' selects the reconnect smoke mode", () => {
    expect(parseSmokeMode("reconnect")).toBe("reconnect");
  });

  test("unknown modes are rejected loudly", () => {
    expect(() => parseSmokeMode("bogus")).toThrow(/unknown NVB_UI_SMOKE/);
  });
});

describe("smoke output formatting", () => {
  test("OK line carries the daemon url", () => {
    expect(formatSmokeOk("http://127.0.0.1:12345")).toBe(
      "UI_SMOKE_OK http://127.0.0.1:12345",
    );
  });

  test("FAIL line is single-line and carries the reason", () => {
    expect(formatSmokeFail(new Error("boom\nbad"))).toBe("UI_SMOKE_FAIL boom bad");
    expect(formatSmokeFail("")).toBe("UI_SMOKE_FAIL unknown error");
  });

  test("reconnect OK line carries the new daemon url", () => {
    expect(formatReconnectOk("http://127.0.0.1:4444")).toBe(
      "UI_RECONNECT_OK http://127.0.0.1:4444",
    );
  });

  test("origin line records what the renderer sent", () => {
    expect(formatSmokeOrigin("null")).toBe("UI_SMOKE_ORIGIN null");
    expect(formatSmokeOrigin("file://")).toBe("UI_SMOKE_ORIGIN file://");
  });
});

describe("main window webPreferences stay hardened", () => {
  const mainSrc = fs.readFileSync(
    path.join(__dirname, "..", "ui", "main.js"),
    "utf8",
  );

  test("sandbox is enabled and isolation stays on", () => {
    expect(mainSrc).toContain("sandbox: true");
    expect(mainSrc).not.toContain("sandbox: false");
    expect(mainSrc).toContain("contextIsolation: true");
    expect(mainSrc).toContain("nodeIntegration: false");
  });

  test("clipboard write is awaited (Electron 44+ returns a Promise)", () => {
    expect(mainSrc).toContain("await clipboard.writeText");
  });
});
