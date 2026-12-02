/* Saved rendering jobs: execution progress survives editor and panel changes. */
(() => {
  function create({state, el, post, api, make, same, notice, errorText, renderSaved, loadSaved}) {
    const viewKind = window.MLWizAnalysisDocuments.kind;
    const waitForRender = () => new Promise((resolve) => setTimeout(resolve, 500));
    const jobRunning = (job) => ["running", "cancelling"].includes(job.status);
  async function cancelRenderAll() {
    if (!state.bulkRender) return;
    el("cp-cancel-render-all").disabled = true;
    try {
      await post("/api/analysis/jobs/cancel", { id: state.bulkRender.id });
      el("cp-bulk-status").textContent = "Cancelling… waiting for the current render to finish.";
    } catch (error) {
      el("cp-cancel-render-all").disabled = false;
      notice(error);
    }
  }

  async function watchBulkRender(job) {
    state.bulkRender = job;
    const cancel = el("cp-cancel-render-all");
    const progress = el("cp-bulk-progress");
    updateBulkButtons();
    el("cp-bulk-progress-wrap").hidden = false;
    try {
      for (;;) {
        state.bulkRender = job;
        progress.max = Math.max(job.total, 1);
        progress.value = job.completed;
        cancel.hidden = !jobRunning(job);
        cancel.disabled = job.status === "cancelling";
        const errors = el("cp-bulk-errors");
        errors.hidden = !job.errors.length;
        errors.replaceChildren(...job.errors.map((e) => make("li", "", `${e.name}: ${e.message}`)));
        el("cp-bulk-status").textContent = job.status === "cancelling"
          ? "Cancelling… waiting for the current render to finish."
          : jobRunning(job)
            ? `Rendering ${Math.min(job.completed + 1, job.total)} of ${job.total}: ${job.current}`
            : `${job.status === "cancelled" ? "Cancelled" : "Finished"}: ${job.completed} of ${job.total} processed · ${job.succeeded} rendered · ${job.errors.length} failed`;
        if (job.last_preview) {
          const preview = job.last_preview;
          for (const record of state.saved) {
            if (same(record.document, preview.document)) record.preview = preview;
          }
          renderSaved();
        }
        if (!jobRunning(job)) break;
        await waitForRender();
        ({ job } = await api(`/api/analysis/jobs?id=${encodeURIComponent(job.id)}`));
      }
      await loadSaved();
    } catch (error) {
      el("cp-bulk-status").textContent = `Render progress disconnected: ${errorText(error)}. Reopen Saved to reconnect.`;
    } finally {
      state.bulkRender = null;
      cancel.hidden = true;
      updateBulkButtons();
    }
  }

  function updateBulkButtons() {
    el("cp-render-all").disabled = !!state.bulkRender || !state.saved.length;
    el("cp-render-missing").disabled = !!state.bulkRender || !state.saved.some(
      (record) => (viewKind(record.document) || "plot") === "plot" && !record.preview
    );
  }

  async function renderAllSaved(missingOnly = false) {
    if (state.bulkRender) return;
    state.bulkRender = { id: null };
    updateBulkButtons();
    el("cp-bulk-status").textContent = "Starting saved renders…";
    try {
      const { job } = await post("/api/analysis/jobs/start", { mode: "bulk", missing_only: missingOnly });
      await watchBulkRender(job);
    } catch (error) {
      state.bulkRender = null;
      updateBulkButtons();
      el("cp-bulk-status").textContent = `Render all failed: ${errorText(error)}`;
    }
  }

  async function reconnectBulkRender() {
    if (state.bulkRender) return;
    try {
      const { job } = await api("/api/analysis/jobs?mode=bulk");
      if (job && !state.bulkRender) await watchBulkRender(job);
    } catch (error) {
      notice(error);
    }
  }


    return {cancelRenderAll, watchBulkRender, updateBulkButtons, renderAllSaved, reconnectBulkRender}; 
  }
  window.MLWizAnalysisJobs = {create};
})();
