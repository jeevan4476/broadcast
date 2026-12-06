(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.NvbReconnect = factory();
})(typeof self !== "undefined" ? self : this, function () {
  const BASE_DELAY_MS = 500;
  const MAX_DELAY_MS = 5000;

  function backoffMs(attempt) {
    const n = Math.max(0, Math.floor(Number(attempt) || 0));
    return Math.min(MAX_DELAY_MS, BASE_DELAY_MS * 2 ** n);
  }

  function statusOf(input) {
    if (typeof input === "number") return input;
    if (input && typeof input === "object") {
      if (typeof input.status === "number") return input.status;
      if (typeof input.statusCode === "number") return input.statusCode;
    }
    return null;
  }

  function failureKind(input) {
    if (input === null || input === undefined) return "network";
    const status = statusOf(input);
    if (status === 401) return "unauthorized";
    if (input instanceof TypeError) return "network";
    const message = String((input && input.message) || input || "");
    if (/failed to fetch|fetch failed|network|ECONNREFUSED|ECONNRESET|connection/i.test(message)) {
      return "network";
    }
    if (status !== null) return "other";
    return "other";
  }

  function shouldReconnect(input) {
    const kind = failureKind(input);
    return kind === "unauthorized" || kind === "network";
  }

  function defaultDelay(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function createReconnectLoop(options) {
    const opts = options || {};
    const attemptReconnect = opts.attemptReconnect;
    const delay = typeof opts.delay === "function" ? opts.delay : defaultDelay;
    const onStateChange =
      typeof opts.onStateChange === "function" ? opts.onStateChange : () => {};
    if (typeof attemptReconnect !== "function") {
      throw new Error("createReconnectLoop requires attemptReconnect");
    }

    let runningPromise = null;
    let stopped = false;

    async function run() {
      let attempt = 0;
      onStateChange("reconnecting", { attempt });
      while (!stopped) {
        let info = null;
        try {
          info = await attemptReconnect(attempt);
        } catch (_) {
          info = null;
        }
        if (info && info.url && info.token) {
          runningPromise = null;
          onStateChange("connected", { attempt, info });
          return info;
        }
        if (stopped) break;
        await delay(backoffMs(attempt));
        attempt += 1;
      }
      runningPromise = null;
      return null;
    }

    return {
      start() {
        if (runningPromise) return runningPromise;
        stopped = false;
        runningPromise = run();
        return runningPromise;
      },
      stop() {
        stopped = true;
      },
      isRunning() {
        return runningPromise !== null;
      },
    };
  }

  return { backoffMs, failureKind, shouldReconnect, createReconnectLoop };
});
