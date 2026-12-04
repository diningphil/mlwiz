/* Updating saved previews runs on the server, so progress survives leaving the tab.
   Only items without a preview or whose results changed are rendered again. */
(() => {
  function create({ state, el, post, api, make, same, notice, errorText, renderSaved, loadSaved }) {
    const wait = () => new Promise((resolve) => setTimeout(resolve, 500));
    const running = (job) => ["running", "cancelling"].includes(job.status);

    async function cancel() {
      if (!state.bulkRender) return;
      el("cp-cancel-update").disabled = true;
      try {
        await post("/api/analysis/jobs/cancel", { id: state.bulkRender.id });
        el("cp-bulk-status").textContent = "Stopping after the current item…";
      } catch (error) {
        el("cp-cancel-update").disabled = false;
        notice(error);
      }
    }

    function status(job) {
      if (job.status === "cancelling") return "Stopping after the current item…";
      if (running(job)) return `Updating ${Math.min(job.completed + 1, job.total)} of ${job.total}: ${job.current}`;
      if (!job.total) return "Every preview is up to date.";
      const failed = job.errors.length ? `, ${job.errors.length} failed` : "";
      return `${job.status === "cancelled" ? "Stopped" : "Done"}: ${job.succeeded} of ${job.total} updated${failed}.`;
    }

    async function watch(job) {
      state.bulkRender = job;
      const stop = el("cp-cancel-update");
      const progress = el("cp-bulk-progress");
      updateButtons();
      el("cp-bulk-progress-wrap").hidden = !job.total;
      try {
        for (;;) {
          state.bulkRender = job;
          progress.max = Math.max(job.total, 1);
          progress.value = job.completed;
          stop.hidden = !running(job);
          stop.disabled = job.status === "cancelling";
          const errors = el("cp-bulk-errors");
          errors.hidden = !job.errors.length;
          errors.replaceChildren(...job.errors.map((e) => make("li", "", `${e.name}: ${e.message}`)));
          el("cp-bulk-status").textContent = status(job);
          if (job.last_preview) {
            for (const record of state.saved) if (same(record.document, job.last_preview.document)) record.preview = job.last_preview;
            renderSaved();
          }
          if (!running(job)) break;
          await wait();
          ({ job } = await api(`/api/analysis/jobs?id=${encodeURIComponent(job.id)}`));
        }
        await loadSaved();
      } catch (error) {
        el("cp-bulk-status").textContent = `Lost track of the update: ${errorText(error)}. Reopen Saved to reconnect.`;
      } finally {
        state.bulkRender = null;
        stop.hidden = true;
        el("cp-bulk-progress-wrap").hidden = true;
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
      el("cp-bulk-status").textContent = "Checking which results changed…";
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

    return { cancel, watch, updateButtons, updatePreviews, reconnect };
  }
  window.MLWizAnalysisJobs = { create };
})();
