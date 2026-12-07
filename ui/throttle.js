"use strict";

// Throttled sender for high-frequency UI events (split-curtain drag):
// posts immediately when at least `intervalMs` has elapsed since the last
// post, otherwise keeps only the latest value and posts it on a trailing
// timer. `flush()` sends any pending value now (used on mouseup).
(function (factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  if (typeof window !== "undefined") window.NvbThrottle = factory();
})(function () {
  function createPostThrottle(post, intervalMs = 50, timers = {}) {
    const now = timers.now || Date.now;
    const setTimeoutFn = timers.setTimeout || setTimeout;
    const clearTimeoutFn = timers.clearTimeout || clearTimeout;
    let lastPostAt = -Infinity;
    let pending = null;
    let timer = null;

    function send(value) {
      lastPostAt = now();
      post(value);
    }

    function push(value) {
      pending = value;
      const elapsed = now() - lastPostAt;
      if (elapsed >= intervalMs) {
        pending = null;
        send(value);
        return;
      }
      if (timer === null) {
        timer = setTimeoutFn(() => {
          timer = null;
          if (pending !== null) {
            const v = pending;
            pending = null;
            send(v);
          }
        }, intervalMs - elapsed);
      }
    }

    function flush() {
      if (timer !== null) {
        clearTimeoutFn(timer);
        timer = null;
      }
      if (pending !== null) {
        const v = pending;
        pending = null;
        send(v);
      }
    }

    return { push, flush };
  }

  return { createPostThrottle };
});
