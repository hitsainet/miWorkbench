/**
 * How long the Steering page waits for a steering task (2026-12-05).
 *
 * The backend derives one budget per request from the work it asks for (the steering time limit +
 * seconds per token x max_new_tokens x (1 + max_new_tokens/1024) x generations; backend `services/steering_budget.py`) and
 * returns it with the task as `timeout_budget_seconds`. The page waits that long plus a margin, so
 * raising max_new_tokens no longer fails Compare at a fixed 5 minutes.
 */
import type { SteeringTaskResponse } from '../api/steering';

/** Seconds the page waits past the backend's budget (result delivery, polling interval). */
export const BUDGET_MARGIN_SECONDS = 60;

/** Only for a backend that returns no budget (older than 2026-12-05): the former fixed wait. */
export const LEGACY_TIMEOUT_MS = 5 * 60 * 1000;

/** The operator-facing names of the two settings (backend RUNTIME_KEYS labels). */
export const BASE_SETTING_LABEL = 'Steering time limit (seconds)';
export const PER_TOKEN_SETTING_LABEL = 'Steering seconds per token';

export function taskBudgetSeconds(task: Pick<SteeringTaskResponse, 'timeout_budget_seconds'>): number | null {
  const b = task.timeout_budget_seconds;
  return typeof b === 'number' && Number.isFinite(b) && b > 0 ? b : null;
}

/** Milliseconds to wait for this task before giving up. */
export function taskTimeoutMs(task: Pick<SteeringTaskResponse, 'timeout_budget_seconds'>): number {
  const budget = taskBudgetSeconds(task);
  return budget === null ? LEGACY_TIMEOUT_MS : (budget + BUDGET_MARGIN_SECONDS) * 1000;
}

/** The error the page shows on a timeout: it names the limit and the settings that set it. */
export function timeoutMessage(
  what: string,
  task: Pick<SteeringTaskResponse, 'timeout_budget_seconds'>,
): string {
  const waited = Math.round(taskTimeoutMs(task) / 1000);
  const budget = taskBudgetSeconds(task);
  const limit = budget === null
    ? `the fixed ${waited} s wait (this server reported no time budget)`
    : `this request's time limit of ${budget} s (${BASE_SETTING_LABEL} + ${PER_TOKEN_SETTING_LABEL} x max new tokens x generations)`;
  return (
    `Timeout: ${what} took longer than ${waited} s, ${limit}. ` +
    `Raise "${PER_TOKEN_SETTING_LABEL}" or "${BASE_SETTING_LABEL}" in Settings > Steering, ` +
    `or lower max new tokens or the number of features.`
  );
}
