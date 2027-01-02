/**
 * The export flow: the gate, the download, publication, and the refusals (033 task 6.4).
 *
 * ⚠ WHAT THESE PIN, AND WHY EACH ONE MATTERS.
 *
 *   * **the gate is REQUIRED below rung 2.** A build that skipped it would export a probe stating
 *     evidence it does not have, and the acknowledgement is the only record that somebody decided
 *     that was acceptable.
 *   * **an SAE probe with no published dictionary cannot be exported at all**, and the section says
 *     why rather than disabling a button. That refusal is not waivable: without the dictionary's
 *     location a consumer cannot encode.
 *   * **no token field exists.** A credential typed into this component would sit in browser state
 *     and in any screenshot of the dialog.
 *
 * MUTATION CONTROLS (each verified to fail this file):
 *   X1  the build skips the dialog below rung 2        → the gate test
 *   X2  the reason floor removed                       → the short-reason test
 *   X3  the SAE refusal removed                        → the sae-blocked tests
 *   X4  download enabled before a build                → the download test
 *   X5  publish enabled before a build                 → the publish-order test
 *   X6  a token field added to the publish dialog       → the secrecy test
 *   X7  the invalidation notice removed                 → the invalidated test
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { AcknowledgeDialog, MIN_REASON_LENGTH } from '../AcknowledgeDialog';
import { ProbeExportSection } from '../ProbeExportSection';
import { PublishProbeDialog } from '../PublishProbeDialog';

const buildDefinition = vi.hoisted(() => vi.fn());
const publishDefinition = vi.hoisted(() => vi.fn());
const sendToMiserver = vi.hoisted(() => vi.fn());
const sendWeightsToMiserver = vi.hoisted(() => vi.fn());

vi.mock('../../../api/probeMonitors', () => ({
  probeMonitorsApi: {
    buildDefinition,
    publishDefinition,
    sendToMiserver,
    sendWeightsToMiserver,
    exportUrl: (id: string) => `/api/v1/probe-monitors/probes/${id}/export`,
  },
}));

function probe(overrides: Record<string, unknown> = {}) {
  return {
    id: 'pm_1',
    run_id: 'pmr_1',
    layer: 11,
    rule: 'mean',
    rule_params: {},
    variant: 'dense',
    sae_id: null,
    sae_feature_indices: null,
    val_metrics: {},
    selected: true,
    threshold: 2.4,
    target_fpr: 0.01,
    realised_fpr: 0.0097,
    threshold_source: 'validation_negatives',
    streamable: true,
    rung: 2,
    rung_reasons: [],
    created_at: '2026-09-26T00:00:00Z',
    ...overrides,
  } as never;
}

beforeEach(() => {
  buildDefinition.mockReset().mockResolvedValue({ task_id: 'task-1', status: 'queued' });
  publishDefinition.mockReset().mockResolvedValue({ task_id: 'task-2', status: 'queued' });
  sendToMiserver.mockReset();
  sendWeightsToMiserver.mockReset();
});

describe('the evidence gate', () => {
  it('builds straight away at rung 2', async () => {
    render(
      <ProbeExportSection probe={probe({ rung: 2 })} rungLanguage="detects on unseen tasks" />
    );
    await userEvent.click(screen.getByTestId('probe-export-build'));
    await waitFor(() => expect(buildDefinition).toHaveBeenCalledTimes(1));
    expect(buildDefinition.mock.calls[0][1]).toEqual({ acknowledgeReason: undefined });
    expect(screen.queryByTestId('probe-acknowledge-dialog')).toBeNull();
  });

  it.each([0, 1])('demands an acknowledgement at rung %i', async (rung) => {
    render(
      <ProbeExportSection probe={probe({ rung })} rungLanguage="trained only" />
    );
    await userEvent.click(screen.getByTestId('probe-export-build'));
    expect(screen.getByTestId('probe-acknowledge-dialog')).toBeInTheDocument();
    // ⚠ NOTHING WAS SENT. A dialog that appears after the request is theatre.
    expect(buildDefinition).not.toHaveBeenCalled();
  });

  it('sends the reason once it is given', async () => {
    render(<ProbeExportSection probe={probe({ rung: 1 })} rungLanguage="detects on held-out data" />);
    await userEvent.click(screen.getByTestId('probe-export-build'));
    await userEvent.type(
      screen.getByTestId('probe-acknowledge-reason'),
      'exploratory monitor, not used for gating'
    );
    await userEvent.click(screen.getByTestId('probe-acknowledge-confirm'));
    await waitFor(() => expect(buildDefinition).toHaveBeenCalledTimes(1));
    expect(buildDefinition.mock.calls[0][1].acknowledgeReason).toContain('exploratory');
  });

  it('shows the server rung wording, not a phrase of its own', () => {
    render(
      <AcknowledgeDialog
        rung={1}
        rungLanguage="detects on held-out data"
        nextStep="evaluate on an out-of-distribution set"
        onCancel={() => {}}
        onConfirm={() => {}}
      />
    );
    expect(screen.getByText(/detects on held-out data/)).toBeInTheDocument();
    expect(screen.getByText(/out-of-distribution set/)).toBeInTheDocument();
  });

  it('refuses a reason under the floor', async () => {
    const onConfirm = vi.fn();
    render(
      <AcknowledgeDialog rung={1} rungLanguage="x" onCancel={() => {}} onConfirm={onConfirm} />
    );
    const confirm = screen.getByTestId('probe-acknowledge-confirm');
    expect(confirm).toBeDisabled();
    await userEvent.type(screen.getByTestId('probe-acknowledge-reason'), 'a'.repeat(MIN_REASON_LENGTH - 1));
    expect(confirm).toBeDisabled();
    await userEvent.type(screen.getByTestId('probe-acknowledge-reason'), 'aa');
    expect(confirm).toBeEnabled();
    await userEvent.click(confirm);
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  it('whitespace does not satisfy the floor', async () => {
    render(<AcknowledgeDialog rung={1} rungLanguage="x" onCancel={() => {}} onConfirm={vi.fn()} />);
    await userEvent.type(screen.getByTestId('probe-acknowledge-reason'), '          ');
    expect(screen.getByTestId('probe-acknowledge-confirm')).toBeDisabled();
  });
});

describe('an SAE probe with no published dictionary', () => {
  const saeProbe = probe({ variant: 'sae', sae_id: 'sae_1', rung: 2 });

  it('explains the refusal instead of just disabling the button', () => {
    render(<ProbeExportSection probe={saeProbe} rungLanguage="detects on unseen tasks" />);
    const notice = screen.getByTestId('probe-export-sae-blocked');
    expect(notice).toHaveTextContent(/cannot encode without it/);
    expect(notice).toHaveTextContent(/acknowledgement does not waive/);
  });

  it('cannot be built', () => {
    render(<ProbeExportSection probe={saeProbe} rungLanguage="x" />);
    expect(screen.getByTestId('probe-export-build')).toBeDisabled();
  });

  it('offers the action that fixes it', async () => {
    const onPushSae = vi.fn();
    render(<ProbeExportSection probe={saeProbe} rungLanguage="x" onPushSae={onPushSae} />);
    await userEvent.click(screen.getByTestId('probe-export-push-sae'));
    expect(onPushSae).toHaveBeenCalledWith('sae_1');
  });

  it('is exportable once the dictionary has a home', () => {
    render(
      <ProbeExportSection probe={saeProbe} rungLanguage="x" saeHfRepo="owner/saes" />
    );
    expect(screen.queryByTestId('probe-export-sae-blocked')).toBeNull();
    expect(screen.getByTestId('probe-export-build')).toBeEnabled();
  });

  it('a DENSE probe is never blocked for this reason', () => {
    render(<ProbeExportSection probe={probe()} rungLanguage="x" />);
    expect(screen.queryByTestId('probe-export-sae-blocked')).toBeNull();
  });
});

describe('download and publish follow the build', () => {
  it('download is inert before a build', () => {
    render(<ProbeExportSection probe={probe()} rungLanguage="x" />);
    const link = screen.getByTestId('probe-export-download');
    expect(link).toHaveAttribute('aria-disabled', 'true');
    expect(link).not.toHaveAttribute('href');
  });

  it('download points at the export route once built', () => {
    render(
      <ProbeExportSection
        probe={probe()}
        rungLanguage="x"
        definitionBuiltAt="2026-09-26T10:00:00Z"
        definitionSha256={'a'.repeat(64)}
      />
    );
    expect(screen.getByTestId('probe-export-download')).toHaveAttribute(
      'href',
      '/api/v1/probe-monitors/probes/pm_1/export'
    );
  });

  it('publish is disabled before a build', () => {
    render(<ProbeExportSection probe={probe()} rungLanguage="x" />);
    expect(screen.getByTestId('probe-export-publish')).toBeDisabled();
  });

  it('publish sends the repo and privacy once built', async () => {
    render(
      <ProbeExportSection
        probe={probe()}
        rungLanguage="x"
        definitionBuiltAt="2026-09-26T10:00:00Z"
      />
    );
    await userEvent.click(screen.getByTestId('probe-export-publish'));
    await userEvent.type(screen.getByTestId('probe-publish-repo'), 'owner/probes');
    await userEvent.click(screen.getByTestId('probe-publish-confirm'));
    await waitFor(() => expect(publishDefinition).toHaveBeenCalledTimes(1));
    expect(publishDefinition.mock.calls[0][1]).toEqual({
      repo_id: 'owner/probes',
      private: true,
    });
  });

  it('a malformed repo id cannot be submitted', async () => {
    render(
      <PublishProbeDialog
        probeName="pm_1"
        rung={2}
        rungLanguage="x"
        onCancel={() => {}}
        onConfirm={vi.fn()}
      />
    );
    const confirm = screen.getByTestId('probe-publish-confirm');
    expect(confirm).toBeDisabled();
    await userEvent.type(screen.getByTestId('probe-publish-repo'), 'no-slash');
    expect(confirm).toBeDisabled();
    await userEvent.type(screen.getByTestId('probe-publish-repo'), '/probes');
    expect(confirm).toBeEnabled();
  });

  it('shows the revision link after a publication', () => {
    render(
      <ProbeExportSection
        probe={probe()}
        rungLanguage="x"
        definitionBuiltAt="2026-09-26T10:00:00Z"
        published={[
          {
            repo_id: 'owner/probes',
            revision: 'abcdef1234567890',
            path: 'p.probe.json',
            private: false,
            at: '2026-09-26T11:00:00Z',
          },
        ]}
      />
    );
    const list = screen.getByTestId('probe-export-published');
    expect(list).toHaveTextContent('owner/probes');
    expect(list).toHaveTextContent('abcdef12');
    expect(screen.getByRole('link', { name: 'owner/probes' })).toHaveAttribute(
      'href',
      'https://huggingface.co/owner/probes'
    );
  });
});

describe('the token never reaches the browser', () => {
  it('the publish dialog has no token field', () => {
    render(
      <PublishProbeDialog
        probeName="pm_1"
        rung={2}
        rungLanguage="x"
        onCancel={() => {}}
        onConfirm={vi.fn()}
      />
    );
    const inputs = screen.getAllByRole('textbox');
    for (const input of inputs) {
      expect(input.getAttribute('data-testid')).not.toMatch(/token/i);
    }
    expect(screen.getByTestId('probe-publish-dialog')).toHaveTextContent(
      /token comes from Settings/i
    );
  });

  it('the publish body carries no credential', async () => {
    render(
      <ProbeExportSection
        probe={probe()}
        rungLanguage="x"
        definitionBuiltAt="2026-09-26T10:00:00Z"
      />
    );
    await userEvent.click(screen.getByTestId('probe-export-publish'));
    await userEvent.type(screen.getByTestId('probe-publish-repo'), 'owner/probes');
    await userEvent.click(screen.getByTestId('probe-publish-confirm'));
    await waitFor(() => expect(publishDefinition).toHaveBeenCalled());
    expect(JSON.stringify(publishDefinition.mock.calls[0])).not.toMatch(/token/i);
  });
});

describe('server errors and invalidation are visible', () => {
  it('a build failure is rendered rather than swallowed', async () => {
    buildDefinition.mockRejectedValue(new Error('422: rung 1 is below the rung 2 an export claims'));
    render(<ProbeExportSection probe={probe({ rung: 2 })} rungLanguage="x" />);
    await userEvent.click(screen.getByTestId('probe-export-build'));
    await waitFor(() =>
      expect(screen.getByTestId('probe-export-error')).toHaveTextContent(/below the rung 2/)
    );
  });

  it('an invalidated definition says so and says why', () => {
    render(
      <ProbeExportSection
        probe={probe()}
        rungLanguage="x"
        definitionBuild={{ invalidated: { reason: 'rung changed 2 -> 3' } }}
      />
    );
    expect(screen.getByTestId('probe-export-invalidated')).toHaveTextContent('rung changed 2 -> 3');
  });

  it('a fresh build shows no invalidation notice', () => {
    render(
      <ProbeExportSection
        probe={probe()}
        rungLanguage="x"
        definitionBuiltAt="2026-09-26T10:00:00Z"
        definitionBuild={{ resolved: { vectors: 16, bytes: 41234 } }}
      />
    );
    expect(screen.queryByTestId('probe-export-invalidated')).toBeNull();
    expect(screen.getByTestId('probe-export-built')).toHaveTextContent('16');
    expect(screen.getByTestId('probe-export-built')).toHaveTextContent('41234');
  });

  /*
   * ⚠ THE OPERATOR IS THE LAST PERSON WHO CAN PREVENT A CONSUMER'S MISTAKE.
   *
   * Measured in 033 acceptance 8.1: re-scoring a definition's 16 vectors from the `messages` it
   * carries missed the recorded score by up to 1.153 against a 0.05 tolerance, on every vector,
   * while scoring the recorded `token_ids` reproduced exactly. `messages` is a reconstruction —
   * this corpus is plain prose wrapped as a single user turn — so re-rendering through the chat
   * template adds six tokens the scored row never had.
   *
   * A consumer handed the file will reasonably score the conversation it shows, fail, and conclude
   * its own implementation is broken. The person exporting it is the last one who can say
   * otherwise, so the warning belongs on this panel.
   */
  describe('the messages/token_ids warning', () => {
    it('warns when the build measured that the conversations do NOT re-tokenize', () => {
      render(
        <ProbeExportSection
          probe={probe()}
          rungLanguage="x"
          definitionBuiltAt="2026-09-26T10:00:00Z"
          definitionBuild={{
            resolved: {
              vectors: 16,
              bytes: 41234,
              messages_reproduce_token_ids: false,
              authoritative_input: 'token_ids',
            },
          }}
        />
      );
      const warning = screen.getByTestId('probe-export-messages-warning');
      expect(warning).toHaveTextContent(/token_ids/);
      expect(warning).toHaveTextContent(/do not re-tokenize/);
      expect(screen.getByTestId('probe-export-authoritative-input')).toHaveTextContent('token_ids');
    });

    it('is silent when they DO re-tokenize', () => {
      render(
        <ProbeExportSection
          probe={probe()}
          rungLanguage="x"
          definitionBuiltAt="2026-09-26T10:00:00Z"
          definitionBuild={{
            resolved: { vectors: 16, bytes: 41234, messages_reproduce_token_ids: true },
          }}
        />
      );
      expect(screen.queryByTestId('probe-export-messages-warning')).toBeNull();
    });

    it('is silent when the exporter did NOT CHECK, which is not the same as False', () => {
      /*
       * A definition built before the field existed records nothing. Warning on that would put a
       * claim on the screen the build record does not make — and would mark every historical
       * definition as suspect on no evidence.
       */
      for (const resolved of [
        { vectors: 16, bytes: 1 },
        { vectors: 16, bytes: 1, messages_reproduce_token_ids: null },
      ]) {
        const { unmount } = render(
          <ProbeExportSection
            probe={probe()}
            rungLanguage="x"
            definitionBuiltAt="2026-09-26T10:00:00Z"
            definitionBuild={{ resolved }}
          />
        );
        expect(screen.queryByTestId('probe-export-messages-warning')).toBeNull();
        unmount();
      }
    });

    it('is silent before anything has been built', () => {
      render(<ProbeExportSection probe={probe()} rungLanguage="x" />);
      expect(screen.queryByTestId('probe-export-messages-warning')).toBeNull();
    });
  });
});

/**
 * Feature 039 (FR-20): the identity rows, the stale badge and the recomputed note.
 *
 * Fixtures differ from the current one in exactly the field under test; the behaviour key is random
 * (no behaviour is named, BR-028). Controls (039 controls record, Slice 2): the identity prop
 * removed at the panel → `probeIdentityWiring.test.tsx` red; the badge's `=== false` loosened →
 * the "never built" case red.
 */
describe('identity (039 FR-20)', () => {
  const D = 'd'.repeat(64);
  const E = 'e'.repeat(64);
  const key = `b-${Math.random().toString(16).slice(2, 10)}`;
  const current = {
    detector_digest: D,
    decision_digest: E,
    decision_revision: 3,
    identity_current: true,
    identity_stale_reason: null,
    identity_source: 'built' as const,
  };

  function renderWith(identity: Record<string, unknown> | null) {
    return render(
      <ProbeExportSection
        probe={probe({ behaviour: key })}
        rungLanguage="x"
        definitionBuiltAt="2026-10-23T10:00:00Z"
        definitionSha256={'a'.repeat(64)}
        identity={identity as never}
      />
    );
  }

  it('shows both digests and the revision for a current build, with no stale badge', () => {
    renderWith(current);
    expect(screen.getByTestId('probe-export-detector-digest').textContent).toContain(D.slice(0, 16));
    expect(screen.getByTestId('probe-export-decision-digest').textContent).toContain(E.slice(0, 16));
    expect(screen.getByTestId('probe-export-decision-revision').textContent).toBe('3');
    expect(screen.queryByTestId('probe-export-identity-stale')).toBeNull();
    expect(screen.queryByTestId('probe-export-identity-recomputed')).toBeNull();
  });

  it('marks a stale build with TEXT, and the reason in the title', () => {
    renderWith({ ...current, identity_current: false, identity_stale_reason: 'decision_recalibrated' });
    const badge = screen.getByTestId('probe-export-identity-stale');
    expect(badge.textContent).toMatch(/stale/);
    expect(badge.getAttribute('title')).toMatch(/re-cut/);
  });

  it('does not claim the decision CHANGED when the bar in force is only unformable (review R1)', () => {
    renderWith({ ...current, identity_current: false, identity_stale_reason: 'decision_not_formable' });
    const badge = screen.getByTestId('probe-export-identity-stale');
    expect(badge.textContent).not.toMatch(/changed/);
    expect(badge.textContent).toMatch(/cannot be written as a decision/);
  });

  it('says nothing about identity for a probe never built (identity_current null is not false)', () => {
    renderWith({ ...current, detector_digest: null, decision_digest: null, decision_revision: null,
                 identity_current: null, identity_source: null });
    expect(screen.queryByTestId('probe-export-identity')).toBeNull();
    expect(screen.queryByTestId('probe-export-identity-stale')).toBeNull();
  });

  it('notes a recomputed identity, and an unstated revision reads "not recorded"', () => {
    renderWith({ ...current, identity_source: 'recomputed', decision_revision: null });
    expect(screen.getByTestId('probe-export-identity-recomputed')).toBeInTheDocument();
    expect(screen.getByTestId('probe-export-decision-revision').textContent).toBe('not recorded');
  });

  it('names no behaviour anywhere in the section', () => {
    const { container } = renderWith(current);
    expect(container.textContent).not.toContain(key);
  });
});

/*
 * 069 FR-069.21 (FTASKS 10.3): the v2 line and the send to miServer. Controls: the `sendToMiserver`
 * call removed from the button → "one POST" red; the `sendWeightsToMiserver` call removed → "Send
 * weights again" red.
 *
 * ⚠ THE FIXTURES ARE THE SHAPES THE BACKEND WRITES (070 follow-up). They used to name
 * `resolved.weights_file` and `{import, weights}`, which neither the builder nor the route ever wrote,
 * so the component read the same wrong keys and every test agreed with it by construction: no build
 * showed its v2 line and "Send weights again" could never appear in production.
 */
const WEIGHTS_SHA = '1a2b3c4d'.repeat(8);
const PARITY_SHA = '5e6f7a8b'.repeat(8);
/** `definition_build` as `probe_definition_builder` records it for a v2 build. */
const V2_BUILD = {
  resolved: { vectors: 16, bytes: 9000, architecture: 'linear' },
  weights: { path: '/data/probe_definitions/pm_1.weights.safetensors', name: 'pm_1.weights.safetensors', sha256: WEIGHTS_SHA, bytes: 4_490_000 },
};
/** A steerable barrier's build: the steering record and its sidecar (070). */
const BARRIER_BUILD = {
  ...V2_BUILD,
  steering: {
    parity_file: { path: '/data/probe_definitions/pm_1.steer-parity.safetensors', name: 'pm_1.steer-parity.safetensors', sha256: PARITY_SHA, bytes: 3_000 },
  },
};
/** `ProbeSendReport` as the send routes answer it. */
function report(overrides: Record<string, unknown> = {}) {
  return {
    probe_id: 'pm_1',
    miserver_probe_id: 'ms_1',
    definition_kind: 'mistudio.probe-definition/v2',
    head_state: 'ready',
    bytes_sent: 4_490_000,
    import_answer: { id: 'ms_1', head_state: 'awaiting_weights' },
    weights_answer: { id: 'ms_1', head_state: 'ready' },
    weights_seconds: 0.5,
    weights_bytes_per_s: 8_980_000,
    steer_parity_file: null,
    steer_parity_state: null,
    steer_parity_answer: null,
    steer_parity_bytes_sent: 0,
    steer_parity_seconds: null,
    steer_parity_bytes_per_s: null,
    next: null,
    ...overrides,
  };
}

describe('069: definition v2 and the send to miServer', () => {
  function mountBuilt(build: Record<string, unknown> = V2_BUILD) {
    render(
      <ProbeExportSection
        probe={probe({ rung: 2 })}
        rungLanguage="detects on unseen tasks"
        definitionBuiltAt="2026-12-27T00:00:00Z"
        definitionSha256={'f'.repeat(64)}
        definitionBuild={build}
      />,
    );
  }

  it('shows the v2 line with the weights size and SHA-256', () => {
    mountBuilt();
    const line = screen.getByTestId('probe-export-v2-line');
    expect(line).toHaveTextContent('Definition v2 · weights file 4.49 MB · SHA-256');
    expect(screen.getByTestId('probe-export-weights-sha')).toBeInTheDocument();
    expect(screen.getByText('mistudio.probe-definition/v2')).toBeInTheDocument();
    // Not a barrier: no sidecar line.
    expect(screen.queryByTestId('probe-export-parity-line')).toBeNull();
  });

  it('a v1 build has no v2 line', () => {
    mountBuilt({ resolved: { vectors: 16, bytes: 9000 } });
    expect(screen.queryByTestId('probe-export-v2-line')).toBeNull();
    expect(screen.getByText('mistudio.probe-definition/v1')).toBeInTheDocument();
  });

  it('Send to miServer posts once and shows ready', async () => {
    sendToMiserver.mockResolvedValue(report());
    mountBuilt();
    await userEvent.click(screen.getByTestId('probe-export-send-miserver'));
    expect(await screen.findByTestId('probe-export-send-state')).toHaveTextContent('miServer: ready');
    expect(sendToMiserver).toHaveBeenCalledTimes(1);
    expect(sendToMiserver.mock.calls[0]).toEqual(['pm_1']);
    expect(screen.queryByTestId('probe-export-send-weights-again')).toBeNull();
    expect(screen.queryByTestId('probe-export-send-sidecar-state')).toBeNull();
    expect(sendWeightsToMiserver).not.toHaveBeenCalled();
  });

  it('awaiting_weights offers Send weights again, which posts once with miServer\'s id', async () => {
    sendToMiserver.mockResolvedValue(
      report({ miserver_probe_id: 'ms_9', import_answer: { id: 'ms_9', head_state: 'awaiting_weights' }, weights_answer: null, head_state: 'awaiting_weights', bytes_sent: 0 }),
    );
    sendWeightsToMiserver.mockResolvedValue(report({ miserver_probe_id: 'ms_9', import_answer: null }));
    mountBuilt();
    await userEvent.click(screen.getByTestId('probe-export-send-miserver'));
    expect(await screen.findByTestId('probe-export-send-state')).toHaveTextContent('miServer: waiting for weights');
    await userEvent.click(screen.getByTestId('probe-export-send-weights-again'));
    await waitFor(() => expect(sendWeightsToMiserver).toHaveBeenCalledTimes(1));
    expect(sendWeightsToMiserver.mock.calls[0]).toEqual(['pm_1', 'ms_9', 'weights']);
    expect(await screen.findByTestId('probe-export-send-state')).toHaveTextContent('miServer: ready');
    expect(sendToMiserver).toHaveBeenCalledTimes(1);
  });

  it("shows miServer's refusal with its code and message", async () => {
    const { APIError } = await import('../../../api/client');
    // The route's body (`_send_refusal`): miServer's code is `miserver_code`; `code` is the route's own.
    sendToMiserver.mockRejectedValue(
      new APIError(413, 'head is 9 GB, ceiling 2 GB', {
        code: 'miserver_refused', step: 'weights', miserver_code: 'PROBE_HEAD_TOO_LARGE',
        message: 'head is 9 GB, ceiling 2 GB', details: {}, miserver_probe_id: 'ms_9', head_state: 'awaiting_weights',
      }),
    );
    sendWeightsToMiserver.mockResolvedValue(report({ miserver_probe_id: 'ms_9', import_answer: null }));
    mountBuilt();
    await userEvent.click(screen.getByTestId('probe-export-send-miserver'));
    const refused = await screen.findByTestId('probe-export-send-refused');
    expect(refused).toHaveTextContent('PROBE_HEAD_TOO_LARGE');
    expect(refused).not.toHaveTextContent('miserver_refused');
    expect(refused).toHaveTextContent('the weights file');
    expect(refused).toHaveTextContent('head is 9 GB, ceiling 2 GB');
    // miServer kept the probe at awaiting_weights: the weights can be sent again without a second import.
    await userEvent.click(screen.getByTestId('probe-export-send-weights-again'));
    await waitFor(() => expect(sendWeightsToMiserver).toHaveBeenCalledTimes(1));
    expect(sendWeightsToMiserver.mock.calls[0]).toEqual(['pm_1', 'ms_9', 'weights']);
    expect(sendToMiserver).toHaveBeenCalledTimes(1);
  });

  it('a refusal before miServer held anything offers no resend', async () => {
    const { APIError } = await import('../../../api/client');
    sendToMiserver.mockRejectedValue(
      new APIError(409, 'exists', { code: 'miserver_refused', step: 'import', miserver_code: 'PROBE_EXISTS', message: 'exists' }),
    );
    mountBuilt();
    await userEvent.click(screen.getByTestId('probe-export-send-miserver'));
    expect(await screen.findByTestId('probe-export-send-refused')).toHaveTextContent('PROBE_EXISTS');
    expect(screen.queryByTestId('probe-export-send-weights-again')).toBeNull();
    expect(screen.queryByTestId('probe-export-send-sidecar')).toBeNull();
  });

  it('says unavailable when miServer is not configured', async () => {
    sendToMiserver.mockResolvedValue({ unavailable: 'miserver', reason: 'MISERVER_URL is not set' });
    mountBuilt();
    await userEvent.click(screen.getByTestId('probe-export-send-miserver'));
    expect(await screen.findByTestId('probe-export-send-unavailable')).toHaveTextContent('MISERVER_URL is not set');
  });

  it('the send button is disabled before a build', () => {
    render(<ProbeExportSection probe={probe({ rung: 2 })} rungLanguage="x" />);
    expect(screen.getByTestId('probe-export-send-miserver')).toBeDisabled();
  });
});

/*
 * 070 follow-up (miServer 056): a steerable barrier's steer-parity sidecar is the third file. The section names it,
 * shows miServer's state for it, and sends it again while miServer waits. Controls: the `'steer_parity'` argument
 * dropped from the sidecar button → the resend test red; the sidecar state line removed → the state tests red.
 */
describe('070: the steer-parity sidecar in the send', () => {
  function mountBarrier() {
    render(
      <ProbeExportSection
        probe={probe({ rung: 2 })}
        rungLanguage="detects on unseen tasks"
        definitionBuiltAt="2026-12-28T00:00:00Z"
        definitionSha256={'f'.repeat(64)}
        definitionBuild={BARRIER_BUILD}
      />,
    );
  }
  const SIDECAR = { path: 'pm_1.steer-parity.safetensors', sha256: PARITY_SHA, bytes: 3_000 };

  it('shows the sidecar beside the weights line', () => {
    mountBarrier();
    expect(screen.getByTestId('probe-export-parity-line')).toHaveTextContent('Steer-parity file 3 KB · SHA-256');
    expect(screen.getByTestId('probe-export-parity-sha')).toBeInTheDocument();
  });

  it('a send that put all three files reads ready for both', async () => {
    sendToMiserver.mockResolvedValue(
      report({ steer_parity_file: SIDECAR, steer_parity_state: 'ready', steer_parity_bytes_sent: 3_000 }),
    );
    mountBarrier();
    await userEvent.click(screen.getByTestId('probe-export-send-miserver'));
    expect(await screen.findByTestId('probe-export-send-state')).toHaveTextContent('miServer: ready');
    expect(screen.getByTestId('probe-export-send-sidecar-state')).toHaveTextContent('Steer-parity file: ready');
    expect(screen.queryByTestId('probe-export-send-sidecar')).toBeNull();
    expect(sendToMiserver).toHaveBeenCalledTimes(1);
    expect(sendWeightsToMiserver).not.toHaveBeenCalled();
  });

  it('a miServer before 056 never asked for the sidecar, and the section says so', async () => {
    sendToMiserver.mockResolvedValue(report({ steer_parity_file: SIDECAR, steer_parity_state: null }));
    mountBarrier();
    await userEvent.click(screen.getByTestId('probe-export-send-miserver'));
    const line = await screen.findByTestId('probe-export-send-sidecar-state');
    expect(line).toHaveTextContent('not sent');
    expect(line).toHaveTextContent('did not ask for it');
    expect(screen.queryByTestId('probe-export-send-sidecar')).toBeNull();
  });

  it('awaiting_sidecar offers the sidecar, which posts once with its file', async () => {
    sendToMiserver.mockResolvedValue(
      report({ steer_parity_file: SIDECAR, steer_parity_state: 'awaiting_sidecar', miserver_probe_id: 'ms_7' }),
    );
    sendWeightsToMiserver.mockResolvedValue(
      report({ steer_parity_file: SIDECAR, steer_parity_state: 'ready', miserver_probe_id: 'ms_7', import_answer: null }),
    );
    mountBarrier();
    await userEvent.click(screen.getByTestId('probe-export-send-miserver'));
    expect(await screen.findByTestId('probe-export-send-sidecar-state')).toHaveTextContent('miServer is waiting for it');
    expect(screen.queryByTestId('probe-export-send-weights-again')).toBeNull();
    await userEvent.click(screen.getByTestId('probe-export-send-sidecar'));
    await waitFor(() => expect(sendWeightsToMiserver).toHaveBeenCalledTimes(1));
    expect(sendWeightsToMiserver.mock.calls[0]).toEqual(['pm_1', 'ms_7', 'steer_parity']);
    await waitFor(() =>
      expect(screen.getByTestId('probe-export-send-sidecar-state')).toHaveTextContent('Steer-parity file: ready'),
    );
    expect(sendToMiserver).toHaveBeenCalledTimes(1);
  });

  it("a refused sidecar shows miServer's code and the file, and offers it again", async () => {
    const { APIError } = await import('../../../api/client');
    sendToMiserver.mockRejectedValue(
      new APIError(422, 'sha differs', {
        code: 'miserver_refused', step: 'steer_parity', miserver_code: 'PROBE_HEAD_SHA_MISMATCH',
        message: 'sha differs', details: { file: 'steer_parity' },
        miserver_probe_id: 'ms_3', head_state: 'ready', steer_parity_state: 'awaiting_sidecar',
      }),
    );
    mountBarrier();
    await userEvent.click(screen.getByTestId('probe-export-send-miserver'));
    const refused = await screen.findByTestId('probe-export-send-refused');
    expect(refused).toHaveTextContent('the steer-parity file');
    expect(refused).toHaveTextContent('PROBE_HEAD_SHA_MISMATCH');
    expect(screen.getByTestId('probe-export-send-sidecar')).toBeInTheDocument();
    expect(screen.queryByTestId('probe-export-send-weights-again')).toBeNull();
  });
});

describe('awaitedFile', () => {
  it('names the weights first, then the sidecar, then nothing', async () => {
    const { awaitedFile } = await import('../ProbeExportSection');
    expect(awaitedFile({ headState: 'awaiting_weights', steerParityState: 'awaiting_sidecar' })).toBe('weights');
    expect(awaitedFile({ headState: 'ready', steerParityState: 'awaiting_sidecar' })).toBe('steer_parity');
    expect(awaitedFile({ headState: 'ready', steerParityState: 'ready' })).toBeNull();
    expect(awaitedFile({ headState: 'ready', steerParityState: null })).toBeNull();
  });
});

/** The REAL client: each send is one POST to its route, with the documented body. */
describe('069: the send routes in api/probeMonitors.ts', () => {
  it('POSTs send-to-miserver and send-weights-to-miserver with {miserver_probe_id, file}', async () => {
    const actual = await vi.importActual<typeof import('../../../api/probeMonitors')>('../../../api/probeMonitors');
    const { routeFetch } = await import('./pw3cFetchRoutes');
    const net = routeFetch([
      ['POST', '/probe-monitors/probes/pm_1/send-to-miserver', report()],
      ['POST', '/probe-monitors/probes/pm_1/send-weights-to-miserver', report({ import_answer: null })],
      ['GET', '/probe-monitors/architectures', { architectures: [] }],
    ]);
    await actual.probeMonitorsApi.sendToMiserver('pm_1');
    await actual.probeMonitorsApi.sendWeightsToMiserver('pm_1', 'ms_9');
    await actual.probeMonitorsApi.sendWeightsToMiserver('pm_1', 'ms_9', 'steer_parity');
    await actual.probeMonitorsApi.listArchitectures();
    expect(net.calls).toEqual([
      { method: 'POST', path: '/probe-monitors/probes/pm_1/send-to-miserver', body: undefined },
      { method: 'POST', path: '/probe-monitors/probes/pm_1/send-weights-to-miserver', body: { miserver_probe_id: 'ms_9', file: 'weights' } },
      { method: 'POST', path: '/probe-monitors/probes/pm_1/send-weights-to-miserver', body: { miserver_probe_id: 'ms_9', file: 'steer_parity' } },
      { method: 'GET', path: '/probe-monitors/architectures', body: undefined },
    ]);
    net.spy.mockRestore();
  });
});
