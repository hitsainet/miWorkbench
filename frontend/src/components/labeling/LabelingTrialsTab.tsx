/**
 * LabelingTrialsTab — prompt-template trials (ENH-014 PW3c FR-3c.5, sweep row A 113).
 *
 * A trial runs ONE labeling prompt template over a fixed feature panel and writes NO feature label: the labels it
 * produces live only in the trial record. Two trials over the same panel compare per feature; trials over different
 * panels are refused by the server (409), never guessed at.
 *
 * Routes (the ones the MCP tools run_labeling_trial, list_labeling_trials, get_labeling_trial and
 * compare_labeling_trials call): POST /labeling/trials, GET /labeling/trials, GET /labeling/trials/{id},
 * GET /labeling/trials/compare/{a}/{b}.
 */

import React, { useCallback, useEffect, useState } from 'react';
import { FlaskConical, RefreshCw } from 'lucide-react';
import {
  compareLabelingTrials,
  getLabelingTrial,
  listLabelingTrials,
  startLabelingTrial,
} from '../../api/labeling';
import { useLabelingPromptTemplatesStore } from '../../stores/labelingPromptTemplatesStore';
import type {
  LabelingTrialComparison,
  LabelingTrialRequest,
  LabelingTrialRow,
  LabelingTrialStarted,
} from '../../types/labeling';
import { COMPONENTS } from '../../config/brand';

/** The route's panel bounds (`LabelingTrialRequest.feature_ids`: 1 to 200). */
const MAX_PANEL = 200;

/** Feature ids from free text: split on commas and whitespace, blanks dropped, first occurrence kept. */
export function parseFeatureIds(text: string): string[] {
  const seen = new Set<string>();
  const ids: string[] = [];
  for (const part of text.split(/[\s,]+/)) {
    const id = part.trim();
    if (id && !seen.has(id)) {
      seen.add(id);
      ids.push(id);
    }
  }
  return ids;
}

function errorText(error: unknown, fallback: string): string {
  if (error && typeof error === 'object') {
    const e = error as { detail?: unknown; message?: unknown };
    if (typeof e.detail === 'string' && e.detail) return e.detail;
    if (typeof e.message === 'string' && e.message) return e.message;
  }
  return fallback;
}

function trialLabel(t: LabelingTrialRow): string {
  return `${t.name || t.trial_run_id} · ${t.prompt_template_id || 'default template'} · ${t.status}`;
}

const fmt = (v: number | null | undefined, digits = 3) =>
  typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '—';

const fieldClass =
  'w-full px-3 py-2 bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-control text-sm text-slate-900 dark:text-slate-100 focus:outline-hidden focus:border-emerald-500';
const labelClass = `block text-xs font-medium ${COMPONENTS.text.secondary} mb-1`;

export const LabelingTrialsTab: React.FC = () => {
  const { templates, fetchTemplates } = useLabelingPromptTemplatesStore();

  // List
  const [trials, setTrials] = useState<LabelingTrialRow[]>([]);
  const [listError, setListError] = useState<string | null>(null);
  const [loadingList, setLoadingList] = useState(false);

  // Run form
  const [extractionId, setExtractionId] = useState('');
  const [featureIdsText, setFeatureIdsText] = useState('');
  const [templateId, setTemplateId] = useState('');
  const [name, setName] = useState('');
  const [method, setMethod] = useState<LabelingTrialRequest['labeling_method']>('openai_compatible');
  const [endpoint, setEndpoint] = useState('');
  const [model, setModel] = useState('');
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [started, setStarted] = useState<LabelingTrialStarted | null>(null);

  // Compare
  const [runA, setRunA] = useState('');
  const [runB, setRunB] = useState('');
  const [comparing, setComparing] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [comparison, setComparison] = useState<LabelingTrialComparison | null>(null);

  const refresh = useCallback(async () => {
    setLoadingList(true);
    try {
      const response = await listLabelingTrials({ limit: 50 });
      setTrials(response.data || []);
      setListError(null);
    } catch (error) {
      setListError(errorText(error, 'Failed to load trials'));
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    if (templates.length === 0) void fetchTemplates();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const featureIds = parseFeatureIds(featureIdsText);

  const handleRun = async () => {
    setRunError(null);
    setStarted(null);
    if (!extractionId.trim()) {
      setRunError('Extraction id is required');
      return;
    }
    if (featureIds.length === 0 || featureIds.length > MAX_PANEL) {
      setRunError(`A panel holds 1 to ${MAX_PANEL} feature ids (you gave ${featureIds.length})`);
      return;
    }
    if (method === 'openai_compatible' && !endpoint.trim()) {
      setRunError('Endpoint URL is required for an OpenAI-compatible judge');
      return;
    }
    // The body the MCP tool sends: required keys always, optional ones only when given (the route forbids extras).
    const request: LabelingTrialRequest = {
      extraction_job_id: extractionId.trim(),
      feature_ids: featureIds,
      labeling_method: method,
    };
    if (templateId) request.prompt_template_id = templateId;
    if (name.trim()) request.name = name.trim();
    if (method === 'openai_compatible' && endpoint.trim()) request.openai_compatible_endpoint = endpoint.trim();
    if (model.trim()) request.openai_compatible_model = model.trim();

    setRunning(true);
    try {
      const result = await startLabelingTrial(request);
      setStarted(result);
      await refresh();
    } catch (error) {
      setRunError(errorText(error, 'Failed to start trial'));
    } finally {
      setRunning(false);
    }
  };

  /** Take a listed trial's panel (extraction + feature ids) so a new template runs on the same panel. */
  const handleUsePanel = async (trialRunId: string) => {
    setRunError(null);
    try {
      const trial = await getLabelingTrial(trialRunId);
      const panel = trial.payload?.panel;
      setExtractionId(panel?.extraction_job_id || trial.extraction_job_id);
      setFeatureIdsText((panel?.feature_ids || []).join('\n'));
    } catch (error) {
      setRunError(errorText(error, 'Failed to read trial'));
    }
  };

  const handleCompare = async () => {
    setCompareError(null);
    setComparison(null);
    setComparing(true);
    try {
      setComparison(await compareLabelingTrials(runA, runB));
    } catch (error) {
      setCompareError(errorText(error, 'Failed to compare trials'));
    } finally {
      setComparing(false);
    }
  };

  const delta = comparison?.detection_delta ?? null;

  return (
    <div className="space-y-6">
      {/* Run */}
      <div className={`${COMPONENTS.card.base} p-4`}>
        <div className="flex items-center gap-2 mb-1">
          <FlaskConical className="w-5 h-5 text-emerald-500" />
          <h2 className={`text-lg font-medium ${COMPONENTS.text.primary}`}>Run a trial</h2>
        </div>
        <p className={`text-sm ${COMPONENTS.text.muted} mb-4`}>
          Runs one prompt template over a fixed feature panel. No feature label is written: the labels live only in
          the trial, so several templates can be compared on the same panel.
        </p>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label htmlFor="trial-extraction" className={labelClass}>Extraction id</label>
            <input id="trial-extraction" className={fieldClass} value={extractionId}
              onChange={(e) => setExtractionId(e.target.value)} placeholder="extr_…" />
          </div>
          <div>
            <label htmlFor="trial-name" className={labelClass}>Name (optional)</label>
            <input id="trial-name" className={fieldClass} value={name}
              onChange={(e) => setName(e.target.value)} placeholder="baseline, v2-negatives…" />
          </div>
          <div className="md:col-span-2">
            <label htmlFor="trial-features" className={labelClass}>
              Feature ids (the panel: 1 to {MAX_PANEL}, separated by commas or new lines)
            </label>
            <textarea id="trial-features" className={`${fieldClass} font-mono`} rows={4} value={featureIdsText}
              onChange={(e) => setFeatureIdsText(e.target.value)} />
            <p className={`text-xs ${COMPONENTS.text.muted} mt-1`}>{featureIds.length} feature ids</p>
          </div>
          <div>
            <label htmlFor="trial-template" className={labelClass}>Prompt template</label>
            <select id="trial-template" className={fieldClass} value={templateId}
              onChange={(e) => setTemplateId(e.target.value)}>
              <option value="">Default template</option>
              {templates.map((t) => (
                <option key={t.id} value={t.id}>{t.name}{t.is_default ? ' (default)' : ''}</option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="trial-method" className={labelClass}>Judge</label>
            <select id="trial-method" className={fieldClass} value={method}
              onChange={(e) => setMethod(e.target.value as LabelingTrialRequest['labeling_method'])}>
              <option value="openai_compatible">OpenAI-compatible endpoint</option>
              <option value="openai">OpenAI</option>
            </select>
          </div>
          {method === 'openai_compatible' && (
            <div>
              <label htmlFor="trial-endpoint" className={labelClass}>Endpoint URL (including /v1)</label>
              <input id="trial-endpoint" className={fieldClass} value={endpoint}
                onChange={(e) => setEndpoint(e.target.value)} placeholder="http://…/v1" />
            </div>
          )}
          <div>
            <label htmlFor="trial-model" className={labelClass}>Model</label>
            <input id="trial-model" className={fieldClass} value={model}
              onChange={(e) => setModel(e.target.value)} />
          </div>
        </div>
        {runError && <p className="mt-3 text-sm text-red-400">{runError}</p>}
        {started && (
          <p className="mt-3 text-sm text-emerald-500">
            Trial {started.trial_run_id} {started.status} on panel {started.panel_id ?? '—'}; it writes no labels.
          </p>
        )}
        <div className="mt-4 flex justify-end">
          <button onClick={() => void handleRun()} disabled={running} className={COMPONENTS.button.primary}>
            {running ? 'Starting…' : 'Run trial'}
          </button>
        </div>
      </div>

      {/* List */}
      <div className={`${COMPONENTS.card.base} p-4`}>
        <div className="flex items-center justify-between mb-3">
          <h2 className={`text-lg font-medium ${COMPONENTS.text.primary}`}>Trials</h2>
          <button onClick={() => void refresh()} disabled={loadingList}
            className={`text-sm flex items-center gap-1 ${COMPONENTS.text.secondary} hover:text-emerald-500`}>
            <RefreshCw className="w-3 h-3" /> Refresh
          </button>
        </div>
        {listError && <p className="text-sm text-red-400 mb-2">{listError}</p>}
        {trials.length === 0 ? (
          <p className={`text-sm ${COMPONENTS.text.muted}`}>{loadingList ? 'Loading trials…' : 'No trials yet'}</p>
        ) : (
          <table className="w-full text-sm">
            <thead>
              <tr className={`text-left text-xs ${COMPONENTS.text.secondary}`}>
                <th className="py-1 pr-2">Trial</th>
                <th className="py-1 pr-2">Template</th>
                <th className="py-1 pr-2">Panel</th>
                <th className="py-1 pr-2">Status</th>
                <th className="py-1 pr-2">Labeled / errors</th>
                <th className="py-1" />
              </tr>
            </thead>
            <tbody>
              {trials.map((t) => (
                <tr key={t.trial_run_id} className={`border-t ${COMPONENTS.border.default} ${COMPONENTS.text.primary}`}>
                  <td className="py-1 pr-2">
                    <div>{t.name || '—'}</div>
                    <div className={`font-mono text-xs ${COMPONENTS.text.muted}`}>{t.trial_run_id}</div>
                  </td>
                  <td className="py-1 pr-2 font-mono text-xs">{t.prompt_template_id || 'default'}</td>
                  <td className="py-1 pr-2 font-mono text-xs">{t.panel_id || '—'}</td>
                  <td className="py-1 pr-2">{t.status}</td>
                  <td className="py-1 pr-2">
                    {t.stats?.labeled ?? '—'} / {t.stats?.errors ?? '—'}
                  </td>
                  <td className="py-1 text-right">
                    <button onClick={() => void handleUsePanel(t.trial_run_id)}
                      aria-label={`Use the panel of ${t.trial_run_id}`}
                      className="text-xs text-emerald-500 hover:text-emerald-400">
                      Use panel
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Compare */}
      <div className={`${COMPONENTS.card.base} p-4`}>
        <h2 className={`text-lg font-medium ${COMPONENTS.text.primary} mb-1`}>Compare two trials</h2>
        <p className={`text-sm ${COMPONENTS.text.muted} mb-4`}>
          Both trials must be over the same panel; the server refuses a pair over different panels.
        </p>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label htmlFor="trial-run-a" className={labelClass}>Baseline (A)</label>
            <select id="trial-run-a" className={fieldClass} value={runA} onChange={(e) => setRunA(e.target.value)}>
              <option value="">Choose a trial</option>
              {trials.map((t) => <option key={t.trial_run_id} value={t.trial_run_id}>{trialLabel(t)}</option>)}
            </select>
          </div>
          <div>
            <label htmlFor="trial-run-b" className={labelClass}>Candidate (B)</label>
            <select id="trial-run-b" className={fieldClass} value={runB} onChange={(e) => setRunB(e.target.value)}>
              <option value="">Choose a trial</option>
              {trials.map((t) => <option key={t.trial_run_id} value={t.trial_run_id}>{trialLabel(t)}</option>)}
            </select>
          </div>
        </div>
        <div className="mt-4 flex justify-end">
          <button onClick={() => void handleCompare()} disabled={!runA || !runB || runA === runB || comparing}
            className={COMPONENTS.button.secondary}>
            {comparing ? 'Comparing…' : 'Compare'}
          </button>
        </div>
        {compareError && <p className="mt-3 text-sm text-red-400">{compareError}</p>}
        {comparison && (
          <div className="mt-4 space-y-2 text-sm" data-testid="trial-comparison">
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <div className={COMPONENTS.stat.container}>
                <div className={COMPONENTS.stat.label}>Label verdict</div>
                <div className={COMPONENTS.text.primary}>{comparison.verdict ?? 'no verdict'}</div>
              </div>
              <div className={COMPONENTS.stat.container}>
                <div className={COMPONENTS.stat.label}>Features compared</div>
                <div className={COMPONENTS.text.primary}>{comparison.compared}</div>
              </div>
              <div className={COMPONENTS.stat.container}>
                <div className={COMPONENTS.stat.label}>Label change rate</div>
                <div className={COMPONENTS.text.primary}>{fmt(comparison.label_change_rate, 2)}</div>
              </div>
              <div className={COMPONENTS.stat.container}>
                <div className={COMPONENTS.stat.label}>Detection Δ (B − A)</div>
                <div className={COMPONENTS.text.primary}>{delta ? fmt(delta.mean_delta) : 'not measured'}</div>
              </div>
            </div>
            <p className={`text-xs ${COMPONENTS.text.muted}`}>
              The label verdict says only whether the wording moved, not whether it improved. The detection delta is
              the quality measure
              {delta && (
                <>
                  : interval {delta.ci ? `[${fmt(delta.ci.low)}, ${fmt(delta.ci.high)}]` : '—'}, smallest
                  detectable effect {fmt(delta.minimum_detectable_effect)}
                  {delta.verdict ? `, verdict ${delta.verdict}` : ''}
                </>
              )}
              .
            </p>
            {(comparison.reason || delta?.reason) && (
              <p className="text-xs text-amber-500">{comparison.reason || delta?.reason}</p>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
