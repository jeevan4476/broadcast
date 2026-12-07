"use strict";

const { describe, expect, test } = require("bun:test");
const { createPostThrottle } = require("../ui/throttle");

// Deterministic clock + scheduler for throttle tests.
function fakeClock() {
  let t = 0;
  let timers = [];
  return {
    now: () => t,
    setTimeout: (fn, ms) => {
      const id = timers.length + 1;
      timers.push({ id, at: t + ms, fn });
      return id;
    },
    clearTimeout: (id) => {
      timers = timers.filter((x) => x.id !== id);
    },
    advance: (ms) => {
      t += ms;
      const due = timers.filter((x) => x.at <= t).sort((a, b) => a.at - b.at);
      timers = timers.filter((x) => x.at > t);
      for (const d of due) d.fn();
    },
  };
}

describe("post throttle (split drag)", () => {
  test("posts immediately, coalesces bursts, flushes latest on demand", () => {
    const clock = fakeClock();
    const sent = [];
    const th = createPostThrottle((v) => sent.push(v), 50, clock);

    th.push(0.1); // immediate (no prior post)
    th.push(0.2);
    th.push(0.3);
    th.push(0.4);
    expect(sent).toEqual([0.1]);

    clock.advance(50); // trailing timer fires with latest only
    expect(sent).toEqual([0.1, 0.4]);

    th.push(0.5); // within window again -> pending
    expect(sent).toEqual([0.1, 0.4]);
    th.flush(); // mouseup flush
    expect(sent).toEqual([0.1, 0.4, 0.5]);

    clock.advance(500); // nothing more fires
    expect(sent).toEqual([0.1, 0.4, 0.5]);
  });

  test("flush with nothing pending is a no-op", () => {
    const clock = fakeClock();
    const sent = [];
    const th = createPostThrottle((v) => sent.push(v), 50, clock);
    th.flush();
    th.push(0.9);
    th.flush();
    expect(sent).toEqual([0.9]);
  });
});
