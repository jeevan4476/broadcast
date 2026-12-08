"use strict";

const { describe, expect, test } = require("bun:test");
const {
  backoffMs,
  failureKind,
  shouldReconnect,
  createReconnectLoop,
} = require("../ui/reconnect");

describe("backoff schedule", () => {
  test("starts at 0.5s, doubles, and caps at 5s", () => {
    expect(backoffMs(0)).toBe(500);
    expect(backoffMs(1)).toBe(1000);
    expect(backoffMs(2)).toBe(2000);
    expect(backoffMs(3)).toBe(4000);
    expect(backoffMs(4)).toBe(5000);
    expect(backoffMs(10)).toBe(5000);
    expect(backoffMs(-1)).toBe(500);
  });
});

describe("failure classification", () => {
  test("401 (status number, object, or Error) is unauthorized", () => {
    expect(failureKind(401)).toBe("unauthorized");
    expect(failureKind({ status: 401 })).toBe("unauthorized");
    const err = new Error("nope");
    err.status = 401;
    expect(failureKind(err)).toBe("unauthorized");
  });

  test("fetch TypeError and connection errors are network failures", () => {
    expect(failureKind(new TypeError("Failed to fetch"))).toBe("network");
    expect(failureKind(new Error("fetch failed"))).toBe("network");
    expect(failureKind(new Error("connect ECONNREFUSED 127.0.0.1:1"))).toBe("network");
  });

  test("other HTTP statuses are not reconnectable", () => {
    expect(failureKind({ status: 500 })).toBe("other");
    expect(failureKind({ status: 403 })).toBe("other");
    expect(shouldReconnect({ status: 500 })).toBe(false);
  });

  test("shouldReconnect covers 401 and network only", () => {
    expect(shouldReconnect(401)).toBe(true);
    expect(shouldReconnect(new TypeError("Failed to fetch"))).toBe(true);
    expect(shouldReconnect(null)).toBe(true);
  });
});

describe("single-flight reconnect loop", () => {
  test("concurrent starts share one loop and one attempt sequence", async () => {
    const delays = [];
    let attempts = 0;
    const states = [];
    const loop = createReconnectLoop({
      attemptReconnect: async () => {
        attempts += 1;
        if (attempts < 3) throw new Error("daemon down");
        return { url: "http://127.0.0.1:9999", token: "tok2" };
      },
      delay: async (ms) => {
        delays.push(ms);
      },
      onStateChange: (s) => states.push(s),
    });

    const p1 = loop.start();
    const p2 = loop.start();
    const p3 = loop.start();
    expect(p2).toBe(p1);
    expect(p3).toBe(p1);
    expect(loop.isRunning()).toBe(true);

    const info = await p1;
    expect(info).toEqual({ url: "http://127.0.0.1:9999", token: "tok2" });
    expect(attempts).toBe(3);
    expect(delays).toEqual([500, 1000]);
    expect(loop.isRunning()).toBe(false);
    expect(states).toContain("reconnecting");
    expect(states[states.length - 1]).toBe("connected");
  });

  test("success resets the backoff counter for the next outage", async () => {
    const delays = [];
    let calls = 0;
    const loop = createReconnectLoop({
      attemptReconnect: async () => {
        calls += 1;
        if (calls === 1 || calls === 3) throw new Error("down");
        return { url: "http://127.0.0.1:1", token: "t" };
      },
      delay: async (ms) => {
        delays.push(ms);
      },
    });
    await loop.start();
    await loop.start();
    expect(delays).toEqual([500, 500]);
  });

  test("stop() ends a pending loop without further attempts", async () => {
    let attempts = 0;
    let releaseDelay = null;
    const loop = createReconnectLoop({
      attemptReconnect: async () => {
        attempts += 1;
        throw new Error("down");
      },
      delay: () =>
        new Promise((resolve) => {
          releaseDelay = resolve;
        }),
    });
    const p = loop.start();
    // Let the first attempt fail and park inside the backoff delay.
    await new Promise((r) => setTimeout(r, 0));
    loop.stop();
    releaseDelay();
    const result = await p;
    expect(result).toBeNull();
    expect(attempts).toBe(1);
    expect(loop.isRunning()).toBe(false);
  });
});

describe("reconnect preview state", () => {
  test("renderer reads camera.running from telemetry, not config", () => {
    const fs = require("fs");
    const path = require("path");
    const src = fs.readFileSync(path.join(__dirname, "..", "ui", "renderer.js"), "utf8");
    expect(src).toContain("fresh.telemetry?.camera?.running");
    expect(src).not.toContain("fresh.config?.camera?.running");
  });
});
