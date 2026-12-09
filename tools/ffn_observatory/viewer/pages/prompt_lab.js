/**
 * FFN Observatory Prompt Lab page.
 * Type arbitrary prompts, view live tokenization decomposition,
 * run prompt observation (runs.observe_prompt), and launch Explore playback.
 *
 * @typedef {import('../gui-contract.js').PageContext} PageContext
 * @typedef {import('../gui-contract.js').JobRecord} JobRecord
 */

import { describeRequestFailure } from '../api.js';

/**
 * Creates an element with optional class and text content.
 * @param {string} tag
 * @param {string} [className]
 * @param {string} [text]
 * @returns {any}
 */
function el(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined && text !== null) element.textContent = text;
  return element;
}

/**
 * Approximate client-side token preview before runner/server execution.
 * Splits on whitespace and punctuation with subword indicator.
 * @param {string} text
 * @returns {string[]}
 */
function approximateTokenPieces(text) {
  if (!text.trim()) return [];
  const words = text.match(/\S+|\s+/g) || [];
  const pieces = [];
  for (const word of words) {
    if (/^\s+$/.test(word)) continue;
    pieces.push(`▁${word}`);
  }
  return pieces;
}

/**
 * @param {HTMLElement} pageRoot
 * @param {PageContext} context
 * @returns {Promise<() => void>}
 */
export async function mountPage(pageRoot, context) {
  let isUnmounted = false;
  /** @type {(() => void)[]} */
  const unmountCallbacks = [];

  pageRoot.replaceChildren();

  // Page Header
  const header = el('header', 'page-header');
  const heading = el('h1', '', 'Prompt Lab');
  const lead = el('p', 'action-description', 'Type text prompts, inspect live tokenization, run prompt activation observation, and step through activations in Explore.');
  header.append(heading, lead);

  // Tokenization Preview Section
  const previewSection = el('section', 'prompt-lab-section token-preview-section');
  previewSection.style.border = '1px solid var(--line)';
  previewSection.style.padding = '16px';
  previewSection.style.background = 'var(--panel)';
  previewSection.style.margin = '16px 0';
  previewSection.style.display = 'grid';
  previewSection.style.gap = '12px';

  const previewHeading = el('h2', '', 'Live Tokenization Preview');
  previewHeading.style.margin = '0';
  const previewStatus = el('p', 'field-help', 'Checking tokenizer availability…');
  previewStatus.setAttribute('role', 'status');

  const previewMeta = el('div', 'preview-meta');
  previewMeta.style.display = 'flex';
  previewMeta.style.gap = '16px';
  previewMeta.style.fontSize = '12px';
  previewMeta.style.color = 'var(--muted)';

  const charCountSpan = el('span', '', 'Characters: 0');
  const tokenCountSpan = el('span', '', 'Tokens: 0');
  previewMeta.append(charCountSpan, tokenCountSpan);

  const chipsContainer = el('div', 'token-chips-container');
  chipsContainer.style.display = 'flex';
  chipsContainer.style.flexWrap = 'wrap';
  chipsContainer.style.gap = '6px';
  chipsContainer.style.minHeight = '32px';

  previewSection.append(previewHeading, previewStatus, previewMeta, chipsContainer);

  // Model Response Card (displays decoded chat text & calc injection when observation succeeds)
  const modelReplyCard = el('section', 'model-reply-card');
  modelReplyCard.style.display = 'none';
  modelReplyCard.style.border = '1px solid var(--accent, #6366f1)';
  modelReplyCard.style.background = 'var(--panel)';
  modelReplyCard.style.padding = '14px 18px';
  modelReplyCard.style.margin = '16px 0';
  modelReplyCard.style.borderRadius = '4px';

  const replyHeader = el('div', 'reply-header');
  replyHeader.style.display = 'flex';
  replyHeader.style.alignItems = 'center';
  replyHeader.style.gap = '8px';
  replyHeader.style.marginBottom = '8px';

  const replyBadge = el('span', 'badge', 'Model Response');
  replyBadge.style.background = 'var(--accent, #6366f1)';
  replyBadge.style.color = '#fff';
  replyBadge.style.fontSize = '11px';
  replyBadge.style.fontWeight = 'bold';
  replyBadge.style.padding = '2px 8px';
  replyBadge.style.borderRadius = '3px';
  replyBadge.style.textTransform = 'uppercase';

  replyHeader.append(replyBadge);

  const replyBody = el('div', 'model-reply-text');
  replyBody.style.fontFamily = 'var(--font-mono, monospace)';
  replyBody.style.fontSize = '15px';
  replyBody.style.lineHeight = '1.6';
  replyBody.style.color = 'var(--ink)';
  replyBody.style.whiteSpace = 'pre-wrap';

  const calcInjectionInfo = el('div', 'calc-injection-info');
  calcInjectionInfo.style.marginTop = '8px';
  calcInjectionInfo.style.fontSize = '12px';
  calcInjectionInfo.style.color = 'var(--muted)';
  calcInjectionInfo.style.display = 'none';

  modelReplyCard.append(replyHeader, replyBody, calcInjectionInfo);

  // Playback Launch Card (displayed when observation succeeds)
  const playbackLaunchCard = el('section', 'playback-launch-card');
  playbackLaunchCard.style.display = 'none';
  playbackLaunchCard.style.border = '1px solid var(--acid)';
  playbackLaunchCard.style.background = 'var(--panel-raised)';
  playbackLaunchCard.style.padding = '14px 18px';
  playbackLaunchCard.style.margin = '16px 0';
  playbackLaunchCard.style.alignItems = 'center';
  playbackLaunchCard.style.justifyContent = 'space-between';
  playbackLaunchCard.style.flexWrap = 'wrap';
  playbackLaunchCard.style.gap = '12px';

  const playbackInfo = el('div', 'playback-info');
  const playbackTitle = el('h3', '', 'Observation Run Ready');
  playbackTitle.style.margin = '0 0 4px';
  const playbackDesc = el('p', 'action-description', 'The prompt was observed and activations were committed to disk.');
  playbackDesc.style.margin = '0';
  playbackInfo.append(playbackTitle, playbackDesc);

  const openExploreBtn = el('button', 'primary-button', 'Open in Explore Playback');
  openExploreBtn.type = 'button';
  playbackLaunchCard.append(playbackInfo, openExploreBtn);

  // Action Panel Slot for runs.observe_prompt
  const actionSlot = el('div', 'observe-prompt-action-slot');
  actionSlot.dataset.actionId = 'runs.observe_prompt';
  actionSlot.style.margin = '20px 0';

  const observer = new MutationObserver(() => {
    for (const label of actionSlot.querySelectorAll('label')) {
      if (label.textContent?.endsWith(' (required)')) {
        label.textContent = label.textContent.slice(0, -' (required)'.length);
      }
    }
  });
  observer.observe(actionSlot, { childList: true, subtree: true });
  unmountCallbacks.push(() => observer.disconnect());

  pageRoot.append(header, previewSection, modelReplyCard, playbackLaunchCard, actionSlot);

  // Check Tokenizer Status
  async function checkTokenizer() {
    try {
      const listing = await context.api.fetchJson('/api/fs/list?path=datasets/stage3_tok_v1');
      if (isUnmounted) return;
      const hasTokenizer = listing?.entries?.some((e) => e.name === 'tok_v1.model');
      if (hasTokenizer) {
        previewStatus.textContent = 'Tokenizer available: datasets/stage3_tok_v1/tok_v1.model';
        previewStatus.className = 'field-help';
      } else {
        previewStatus.className = 'field-error';
        previewStatus.textContent = 'Tokenizer missing: datasets/stage3_tok_v1/tok_v1.model. Check that shared assets are linked.';
      }
    } catch (error) {
      if (isUnmounted) return;
      previewStatus.className = 'field-help';
      previewStatus.textContent = 'Tokenizer: datasets/stage3_tok_v1/tok_v1.model';
    }
  }

  /**
   * Update token preview chips and metrics.
   * @param {string} promptText
   * @param {{tid?: number, piece: string}[]} [exactTokens]
   */
  function updateTokenPreview(promptText, exactTokens) {
    charCountSpan.textContent = `Characters: ${promptText.length}`;
    chipsContainer.replaceChildren();

    if (exactTokens && exactTokens.length > 0) {
      tokenCountSpan.textContent = `Tokens: ${exactTokens.length}`;
      for (const item of exactTokens) {
        const chip = el('span', 'token-chip');
        chip.style.border = '1px solid var(--accent-border)';
        chip.style.padding = '3px 8px';
        chip.style.borderRadius = '3px';
        chip.style.background = 'var(--panel)';
        chip.style.font = '11px/1.5 "DM Mono", monospace';
        chip.style.color = 'var(--acid)';
        chip.textContent = item.tid !== undefined ? `[${item.tid}] ${item.piece}` : item.piece;
        chipsContainer.append(chip);
      }
      return;
    }

    const approxPieces = approximateTokenPieces(promptText);
    tokenCountSpan.textContent = `Tokens (estimated): ${approxPieces.length}`;
    if (approxPieces.length === 0) {
      chipsContainer.append(el('span', 'field-help', 'Type a prompt below to preview tokenization pieces.'));
      return;
    }

    for (const piece of approxPieces) {
      const chip = el('span', 'token-chip');
      chip.style.border = '1px solid var(--line)';
      chip.style.padding = '3px 8px';
      chip.style.borderRadius = '3px';
      chip.style.background = 'var(--panel-raised)';
      chip.style.font = '11px/1.5 "DM Mono", monospace';
      chip.style.color = 'var(--ink)';
      chip.textContent = piece;
      chipsContainer.append(chip);
    }
  }

  // Parse token decomposition from observe_prompt job log lines
  /** @param {string} logText */
  function parseTokensFromJobLog(logText) {
    const tokens = [];
    const pattern = /\[\s*(\d+)\]\s*Token\s+(\d+)\s*->\s*('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")/g;
    let match;
    while ((match = pattern.exec(logText)) !== null) {
      try {
        const tid = parseInt(match[2], 10);
        const piece = JSON.parse(match[3].replace(/^'/, '"').replace(/'$/, '"'));
        tokens.push({ tid, piece });
      } catch {
        tokens.push({ tid: parseInt(match[2], 10), piece: match[3] });
      }
    }
    return tokens;
  }

  /** @param {JobRecord} job */
  async function handleObservePromptSuccess(job) {
    const producedRun = /** @type {string} */ (job.parameters?.out || 'build/ffn_observatory/custom-prompt-run');
    playbackLaunchCard.style.display = 'flex';
    playbackDesc.textContent = `Run created at ${producedRun}. Switch to this run and explore activations.`;

    // Advance the output directory field so a subsequent submission won't collide with the one just created
    const outInput = actionSlot.querySelector('[name="out"]');
    if (outInput && 'value' in outInput) {
      const now = new Date();
      const pad = (n) => String(n).padStart(2, '0');
      const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
      outInput.value = `build/ffn_observatory/custom-prompt-run-${stamp}`;
    }

    // Try reading lines from full job record
    const jobParsed = /** @type {any} */ (job.result?.parsed);
    let lines = Array.isArray(jobParsed?.lines) ? jobParsed.lines : null;
    if ((!lines || !lines.length) && typeof context.api.fetchJob === 'function' && job.job_id) {
      try {
        const fullJob = await context.api.fetchJob(job.job_id);
        const fullParsed = /** @type {any} */ (fullJob.result?.parsed);
        lines = Array.isArray(fullParsed?.lines) ? fullParsed.lines : null;
      } catch {}
    }

    if (lines && Array.isArray(lines)) {
      let foundReply = '';
      let foundInjection = '';
      for (const line of lines) {
        const trimmed = typeof line === 'string' ? line.trim() : '';
        if (trimmed.startsWith('Reply: ')) {
          foundReply = trimmed.substring(7);
        } else if (trimmed.startsWith('Calculator Injection: ')) {
          foundInjection = trimmed.substring(22);
        }
      }
      if (foundReply) {
        modelReplyCard.style.display = 'block';
        replyBody.textContent = foundReply;
        if (foundInjection) {
          calcInjectionInfo.style.display = 'block';
          calcInjectionInfo.textContent = `Calculator evaluation: ${foundInjection}`;
        } else {
          calcInjectionInfo.style.display = 'none';
        }
      }
    }

    openExploreBtn.onclick = async () => {
      openExploreBtn.disabled = true;
      openExploreBtn.textContent = 'Switching run…';
      try {
        await context.api.postJson('/api/server/switch-run', { run_path: producedRun });
        if (isUnmounted) return;
        context.toast(`Switched active run to ${producedRun}`, 'success');
        context.router.navigate('#/explore');
      } catch (error) {
        if (isUnmounted) return;
        context.toast(`Could not switch active run: ${describeRequestFailure(error)}`, 'error');
        openExploreBtn.disabled = false;
        openExploreBtn.textContent = 'Open in Explore Playback';
      }
    };
  }

  // Mount the action panel for runs.observe_prompt
  async function mountObservePromptAction() {
    if (typeof context.renderActionPanel !== 'function') return;

    const unmount = await context.renderActionPanel(actionSlot, 'runs.observe_prompt');
    unmountCallbacks.push(unmount);

    // Bind prompt input change to live token preview
    const promptInput = actionSlot.querySelector('[name="prompt"]');
    if (promptInput) {
      const handleInput = () => {
        const value = 'value' in promptInput ? /** @type {HTMLTextAreaElement} */ (promptInput).value : '';
        updateTokenPreview(value);
      };
      promptInput.addEventListener('input', handleInput);
      handleInput();
    }

    // Monitor for successful runs.observe_prompt jobs
    const pollTimer = setInterval(async () => {
      if (isUnmounted) {
        clearInterval(pollTimer);
        return;
      }
      try {
        const jobs = await context.api.listJobs({ actionId: 'runs.observe_prompt', limit: 1 });
        if (jobs && jobs.length > 0) {
          const latest = jobs[0];
          if (latest.state === 'succeeded') {
            handleObservePromptSuccess(latest);
          }
        }
      } catch {
        // ignore polling errors
      }
    }, 2000);
    unmountCallbacks.push(() => clearInterval(pollTimer));
  }

  await Promise.all([checkTokenizer(), mountObservePromptAction()]);

  return () => {
    isUnmounted = true;
    for (const unmount of unmountCallbacks) unmount();
  };
}
