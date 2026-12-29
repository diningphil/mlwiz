/* Background jobs run on the server, so they continue when you leave the tab.
   follower() shows what a job is doing in a progress box, in the editor and in
   Saved; create() updates the previews of the saved items that need it. */
(() => {
  const POLL = 150; // milliseconds
  const running = (job) => ["running", "cancelling"].includes(job.status);
  const errorsOf = (job) => job.errors.map((error) => error.message).join("\n");

  /** What a job is doing, and which share of it is done (null while unknown). */
  function progressOf(job) {
    const { text, completed, total } = job.progress;
    const share = total ? completed / total : null;
    if (job.status === "cancelling") return { text: "Stopping after the current step…", share };
    if (job.mode !== "bulk" || !job.total) return { text, share };
    const position = `Updating ${Math.min(job.completed + 1, job.total)} of ${job.total}`;
    return { text: `${position}: ${job.current?.name || ""} · ${text}`, share: (job.completed + (share || 0)) / job.total };
  }

  function duration(seconds) {
    const whole = Math.floor(seconds);
    return whole < 60 ? `${whole} s` : `${Math.floor(whole / 60)} min ${whole % 60} s`;
  }

  /** Shows one job at a time in ``box``: its progress, the elapsed time and a Cancel button. */
  function follower({ box, api, post, notice }) {
    const bar = box.querySelector("progress"), stop = box.querySelector("button");
    let shown = null;

    function show(job) {
      const { text, share } = progressOf(job);
      if (share === null) bar.removeAttribute("value"); else bar.value = share;
      box.querySelector(".cp-progress-text").textContent = text;
      box.querySelector(".cp-progress-time").textContent = duration(job.elapsed || 0);
      stop.disabled = job.status !== "running";
      box.hidden = !running(job);
    }

    async function cancel(id = shown?.id) {
      if (!id) return;
      if (id === shown?.id) stop.disabled = true;
      try { await post("/api/analysis/jobs/cancel", { id }); }
      catch (error) { stop.disabled = false; notice(error); }
    }

    /** Wait until the job ends and return it; ``update`` sees every state of it. */
    async function follow(job, update = () => {}) {
      const id = job.id;
      shown = { id };
      const mine = shown;
      try {
        for (;;) {
          if (shown === mine) show(job);
          update(job);
          if (!running(job)) return job;
          await new Promise((resolve) => setTimeout(resolve, POLL));
          ({ job } = await api(`/api/analysis/jobs?id=${encodeURIComponent(id)}`));
        }
      } finally {
        if (shown === mine) {
          shown = null;
          box.hidden = true;
        }
      }
    }

    stop.addEventListener("click", () => cancel());
    return { follow, cancel };
  }

  /** Updates the previews of the saved items that have none, or whose results changed. */
  function create({ state, el, post, api, make, notice, errorText, renderSaved, loadSaved }) {
    const progress = follower({ box: el("cp-bulk-progress"), api, post, notice });

    function summary(job) {
      const failed = job.errors.length ? `, ${job.errors.length} failed` : "";
      if (job.status === "cancelled") return `Stopped: ${job.succeeded} of ${job.total} updated${failed}.`;
      if (!job.total && !failed) return "Every preview is up to date.";
      return `Done: ${job.succeeded} of ${job.total} updated${failed}.`;
    }

    async function showPreview(id) {
      const [record] = (await api(`/api/analysis/items?id=${encodeURIComponent(id)}`)).items;
      state.saved = state.saved.map((item) => item.id === id ? record : item);
      renderSaved();
    }

    async function watch(job) {
      state.bulkRender = job;
      updateButtons();
      el("cp-bulk-status").textContent = "";
      const updated = new Set();
      try {
        await loadSaved();
        const done = await progress.follow(job, (next) => {
          const moved = next.current?.id !== state.bulkRender.current?.id;
          state.bulkRender = next;
          const errors = el("cp-bulk-errors");
          errors.hidden = !next.errors.length;
          errors.replaceChildren(...next.errors.map((e) => make("li", "", e.name ? `${e.name}: ${e.message}` : e.message)));
          if (moved) renderSaved();
          const key = next.last_preview && `${next.last_preview.id} ${next.last_preview.rendered}`;
          if (key && running(next) && !updated.has(key)) {
            updated.add(key);
            showPreview(next.last_preview.id).catch(notice);
          }
        });
        el("cp-bulk-status").textContent = summary(done);
        state.bulkRender = null;
        await loadSaved();
      } catch (error) {
        el("cp-bulk-status").textContent = `Lost track of the update: ${errorText(error)}. Reopen Saved to reconnect.`;
      } finally {
        state.bulkRender = null;
        updateButtons();
      }
    }

    function updateButtons() {
      el("cp-update-previews").disabled = !!state.bulkRender || !state.saved.length;
    }

    async function updatePreviews() {
      if (state.bulkRender) return;
      state.bulkRender = { id: null };
      updateButtons();
      try {
        const { job } = await post("/api/analysis/jobs/start", { mode: "bulk", update_only: true });
        await watch(job);
      } catch (error) {
        state.bulkRender = null;
        updateButtons();
        el("cp-bulk-status").textContent = `Could not update previews: ${errorText(error)}`;
      }
    }

    async function reconnect() {
      if (state.bulkRender) return;
      try {
        const { job } = await api("/api/analysis/jobs?mode=bulk");
        if (job && !state.bulkRender && running(job)) await watch(job);
      } catch (error) {
        notice(error);
      }
    }

    return { cancel: progress.cancel, updateButtons, updatePreviews, reconnect };
  }

  window.MLWizAnalysisJobs = { create, follower, errorsOf };
})();
