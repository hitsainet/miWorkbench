/**
 * ENH-016 053 FR-8: the consumer-checks card — one request with its payload, `not_run` read with miServer's reason and
 * the next step (nothing queued), and a queued run followed to its end.
 *
 * MUTATION CONTROLS: unmount <ConsumerChecksCard/> from JLensPanel -> the panel test reads no card; send no `gpu` ->
 * the payload assertion fails; read `not_run` as queued -> the not-run test fails.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { ConsumerChecksCard } from './ConsumerChecksCard';

const NOT_RUN = {
  status: 'not_run' as const, slug: 'tiny-lm', lens_sha256: 'abc', task_id: null, model_id: 'm',
  miserver_lens_id: null, reason: 'miServer holds these bytes but does not mount them',
  next: [{ tool: 'miserver_mount_jlens_lens', args: {}, why: 'mount it' }], results: {},
};

describe('ConsumerChecksCard (053 FR-8)', () => {
  it('sends one request for this lens with the card choice, and reads not_run with the reason and next step', async () => {
    const api = { runConsumerChecks: vi.fn().mockResolvedValue(NOT_RUN) };
    const taskStatus = vi.fn();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<ConsumerChecksCard slug="tiny-lm" api={api as any} taskStatus={taskStatus} />);
    fireEvent.click(screen.getByTestId('jlens-consumer-checks-open'));
    fireEvent.click(screen.getByTestId('jlens-consumer-checks-run'));
    const line = await screen.findByTestId('jlens-consumer-checks-not-run');
    expect(api.runConsumerChecks).toHaveBeenCalledTimes(1);
    expect(api.runConsumerChecks).toHaveBeenCalledWith('tiny-lm', 'auto');
    expect(line.textContent).toMatch(/does not mount them/);
    expect(line.textContent).toMatch(/miserver_mount_jlens_lens/);
    expect(taskStatus).not.toHaveBeenCalled();
  });

  it('follows a queued run to the end', async () => {
    const api = { runConsumerChecks: vi.fn().mockResolvedValue({ ...NOT_RUN, status: 'queued', task_id: 'task-0123456789', reason: null, next: [] }) };
    const taskStatus = vi.fn().mockResolvedValue({ state: 'SUCCESS', result: { results: {} } });
    vi.useFakeTimers({ shouldAdvanceTime: true });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<ConsumerChecksCard slug="tiny-lm" api={api as any} taskStatus={taskStatus} />);
    fireEvent.click(screen.getByTestId('jlens-consumer-checks-open'));
    fireEvent.click(screen.getByTestId('jlens-consumer-checks-run'));
    expect(await screen.findByTestId('jlens-consumer-checks-running')).toBeTruthy();
    await vi.advanceTimersByTimeAsync(6000);
    await waitFor(() => expect(screen.getByTestId('jlens-consumer-checks-finished')).toBeTruthy());
    expect(taskStatus).toHaveBeenCalledWith('task-0123456789');
    vi.useRealTimers();
  });

  it('cannot run without a lens', () => {
    const api = { runConsumerChecks: vi.fn() };
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<ConsumerChecksCard slug="" api={api as any} />);
    expect(screen.getByTestId('jlens-consumer-checks-open')).toBeDisabled();
  });
});
