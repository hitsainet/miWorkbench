/**
 * ENH-014 PW3c FR-3c.5 (sweep row A 113): a Trials tab in the Labeling panel — run, list, compare.
 *
 * Drives the REAL LabelingPanel (so the tab's mount is under test, not only the tab) and the real `api/labeling.ts`
 * functions, spying only on `fetch`. The labeling-jobs store and its socket hook are stubbed: the Jobs view is not
 * under test and its fetches would only add noise to the request record.
 *
 * NEGATIVE CONTROLS (PW3c review notes):
 *   N1 delete `const result = await startLabelingTrial(request);` (and its use)  -> the run test fails
 *   N2 delete `setComparison(await compareLabelingTrials(runA, runB));`           -> the compare test fails
 *   N3 delete the `{activeTab === 'trials' && <LabelingTrialsTab />}` mount line   -> every test here fails
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';

vi.mock('../../config/api', () => ({
  API_BASE_URL: 'http://localhost:8000',
  WS_URL: '',
  WS_PATH: '/ws/socket.io',
}));

const JOBS_STATE = {
  labelingJobs: [], isLoading: false, error: null,
  fetchLabelingJobs: vi.fn(), cancelLabeling: vi.fn(), deleteLabeling: vi.fn(),
};
vi.mock('../../stores/labelingStore', () => ({ useLabelingStore: () => JOBS_STATE }));
vi.mock('../../hooks/useLabelingWebSocket', () => ({ useLabelingWebSocket: vi.fn() }));

const TEMPLATES_STATE = {
  templates: [
    { id: 'lpt_default', name: 'Default', is_default: true },
    { id: 'lpt_v2', name: 'v2 negatives', is_default: false },
  ],
  fetchTemplates: vi.fn(),
};
vi.mock('../../stores/labelingPromptTemplatesStore', () => ({
  useLabelingPromptTemplatesStore: () => TEMPLATES_STATE,
}));

import { LabelingPanel } from '../panels/LabelingPanel';
import { parseFeatureIds } from './LabelingTrialsTab';

const BASE = 'http://localhost:8000/api/v1';

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const ROW = (id: string, name: string, template: string | null) => ({
  trial_run_id: id, panel_id: 'pnl_1', name, prompt_template_id: template, status: 'completed',
  extraction_job_id: 'extr_1', stats: { panel_size: 3, labeled: 3, errors: 0 },
  created_at: '2026-11-30T00:00:00Z', completed_at: '2026-11-30T00:05:00Z',
});
const LIST = { data: [ROW('ltr_a', 'baseline', null), ROW('ltr_b', 'v2', 'lpt_v2')], meta: { limit: 50, offset: 0 } };

type Call = { url: string; method: string; body: unknown };
function recorded(spy: ReturnType<typeof vi.spyOn>): Call[] {
  return spy.mock.calls.map(([u, i]) => {
    const init = (i ?? {}) as RequestInit;
    return { url: String(u), method: init.method ?? 'GET', body: init.body ? JSON.parse(String(init.body)) : undefined };
  });
}

async function openTrials() {
  render(<LabelingPanel />);
  await act(async () => {
    fireEvent.click(screen.getByRole('tab', { name: 'Trials' }));
  });
  await screen.findByText('ltr_a');
}

describe('Labeling panel — Trials tab (A 113)', () => {
  let fetchSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    vi.clearAllMocks();
    fetchSpy = vi.spyOn(globalThis, 'fetch');
  });
  afterEach(() => fetchSpy.mockRestore());

  it('lists trials only once the Trials tab is chosen', async () => {
    fetchSpy.mockResolvedValue(json(LIST));
    render(<LabelingPanel />);
    expect(fetchSpy).not.toHaveBeenCalled();
    await act(async () => {
      fireEvent.click(screen.getByRole('tab', { name: 'Trials' }));
    });
    expect(await screen.findByText('ltr_b')).toBeInTheDocument();
    expect(recorded(fetchSpy)).toEqual([{ url: `${BASE}/labeling/trials?limit=50`, method: 'GET', body: undefined }]);
  });

  it('takes a listed trial\'s panel, then runs a new template on it in ONE POST with the exact body', async () => {
    fetchSpy.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === `${BASE}/labeling/trials?limit=50`) return json(LIST);
      if (url === `${BASE}/labeling/trials/ltr_a`) {
        return json({
          ...ROW('ltr_a', 'baseline', null), error: null,
          payload: { panel: { panel_id: 'pnl_1', extraction_job_id: 'extr_1', feature_ids: ['f_1', 'f_2', 'f_3'], size: 3 } },
        });
      }
      if (url === `${BASE}/labeling/trials` && init?.method === 'POST') {
        return json({ trial_run_id: 'ltr_c', labeling_job_id: 'lj_c', panel_id: 'pnl_1', status: 'queued', writes_labels: false }, 201);
      }
      return json({ detail: `unexpected ${url}` }, 500);
    });
    await openTrials();

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Use the panel of ltr_a' }));
    });
    await waitFor(() => expect((screen.getByLabelText('Extraction id') as HTMLInputElement).value).toBe('extr_1'));
    expect((screen.getByLabelText(/^Feature ids/) as HTMLTextAreaElement).value).toBe('f_1\nf_2\nf_3');

    fireEvent.change(screen.getByLabelText('Prompt template'), { target: { value: 'lpt_v2' } });
    fireEvent.change(screen.getByLabelText('Name (optional)'), { target: { value: ' v3 ' } });
    fireEvent.change(screen.getByLabelText('Endpoint URL (including /v1)'), { target: { value: 'http://miserver/v1' } });
    fireEvent.change(screen.getByLabelText('Model'), { target: { value: 'qwen3' } });

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Run trial' }));
    });
    expect(await screen.findByText(/Trial ltr_c queued on panel pnl_1; it writes no labels/)).toBeInTheDocument();

    const posts = recorded(fetchSpy).filter((c) => c.method === 'POST');
    expect(posts).toEqual([{
      url: `${BASE}/labeling/trials`,
      method: 'POST',
      body: {
        extraction_job_id: 'extr_1',
        feature_ids: ['f_1', 'f_2', 'f_3'],
        labeling_method: 'openai_compatible',
        prompt_template_id: 'lpt_v2',
        name: 'v3',
        openai_compatible_endpoint: 'http://miserver/v1',
        openai_compatible_model: 'qwen3',
      },
    }]);
    // Everything, in order: list, the panel read, the one run, the list refresh.
    expect(recorded(fetchSpy).map((c) => `${c.method} ${c.url}`)).toEqual([
      `GET ${BASE}/labeling/trials?limit=50`,
      `GET ${BASE}/labeling/trials/ltr_a`,
      `POST ${BASE}/labeling/trials`,
      `GET ${BASE}/labeling/trials?limit=50`,
    ]);
  });

  it('sends only the keys given: default template and the OpenAI judge carry no template id or endpoint', async () => {
    fetchSpy.mockImplementation(async (_input: RequestInfo | URL, init?: RequestInit) =>
      init?.method === 'POST'
        ? json({ trial_run_id: 'ltr_d', labeling_job_id: 'lj_d', panel_id: 'pnl_9', status: 'queued', writes_labels: false }, 201)
        : json(LIST));
    await openTrials();
    fireEvent.change(screen.getByLabelText('Extraction id'), { target: { value: 'extr_9' } });
    fireEvent.change(screen.getByLabelText(/^Feature ids/), { target: { value: 'f_9, f_8\nf_9' } });
    fireEvent.change(screen.getByLabelText('Judge'), { target: { value: 'openai' } });
    expect(screen.queryByLabelText('Endpoint URL (including /v1)')).not.toBeInTheDocument();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Run trial' }));
    });
    const posts = recorded(fetchSpy).filter((c) => c.method === 'POST');
    expect(posts).toHaveLength(1);
    expect(posts[0].body).toEqual({ extraction_job_id: 'extr_9', feature_ids: ['f_9', 'f_8'], labeling_method: 'openai' });
  });

  it('refuses to send without an endpoint for an OpenAI-compatible judge', async () => {
    fetchSpy.mockResolvedValue(json(LIST));
    await openTrials();
    fireEvent.change(screen.getByLabelText('Extraction id'), { target: { value: 'extr_1' } });
    fireEvent.change(screen.getByLabelText(/^Feature ids/), { target: { value: 'f_1' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Run trial' }));
    });
    expect(screen.getByText('Endpoint URL is required for an OpenAI-compatible judge')).toBeInTheDocument();
    expect(recorded(fetchSpy).filter((c) => c.method === 'POST')).toEqual([]);
  });

  it('compares A against B in one GET and shows both verdicts', async () => {
    fetchSpy.mockImplementation(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/compare/')) {
        return json({
          run_a: 'ltr_a', run_b: 'ltr_b', comparable: true, verdict: 'b_differs', compared: 3, reason: null,
          label_change_rate: 0.67,
          detection_delta: { verdict: 'b_better', mean_delta: 0.046, ci: { low: 0.011, high: 0.082 }, minimum_detectable_effect: 0.03, reason: null },
        });
      }
      return json(LIST);
    });
    await openTrials();
    fireEvent.change(screen.getByLabelText('Baseline (A)'), { target: { value: 'ltr_a' } });
    fireEvent.change(screen.getByLabelText('Candidate (B)'), { target: { value: 'ltr_b' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Compare' }));
    });
    const result = await screen.findByTestId('trial-comparison');
    expect(result).toHaveTextContent('b_differs');
    expect(result).toHaveTextContent('0.046');
    expect(result).toHaveTextContent('[0.011, 0.082]');
    expect(result).toHaveTextContent('verdict b_better');
    const compares = recorded(fetchSpy).filter((c) => c.url.includes('/compare/'));
    expect(compares).toEqual([{ url: `${BASE}/labeling/trials/compare/ltr_a/ltr_b`, method: 'GET', body: undefined }]);
    expect(recorded(fetchSpy)).toHaveLength(2);
  });

  it('shows the server\'s refusal of a pair over different panels', async () => {
    fetchSpy.mockImplementation(async (input: RequestInfo | URL) =>
      String(input).includes('/compare/')
        ? json({ detail: 'trials are over different panels' }, 409)
        : json(LIST));
    await openTrials();
    fireEvent.change(screen.getByLabelText('Baseline (A)'), { target: { value: 'ltr_a' } });
    fireEvent.change(screen.getByLabelText('Candidate (B)'), { target: { value: 'ltr_b' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Compare' }));
    });
    expect(await screen.findByText('trials are over different panels')).toBeInTheDocument();
    expect(screen.queryByTestId('trial-comparison')).not.toBeInTheDocument();
  });

  it('Compare stays disabled until two different trials are chosen', async () => {
    fetchSpy.mockResolvedValue(json(LIST));
    await openTrials();
    const button = screen.getByRole('button', { name: 'Compare' });
    expect(button).toBeDisabled();
    fireEvent.change(screen.getByLabelText('Baseline (A)'), { target: { value: 'ltr_a' } });
    fireEvent.change(screen.getByLabelText('Candidate (B)'), { target: { value: 'ltr_a' } });
    expect(button).toBeDisabled();
  });
});

describe('parseFeatureIds', () => {
  it('splits on commas and whitespace, drops blanks and repeats', () => {
    expect(parseFeatureIds(' f_1,f_2\n\nf_3  f_1 ,')).toEqual(['f_1', 'f_2', 'f_3']);
    expect(parseFeatureIds('   ')).toEqual([]);
  });
});
