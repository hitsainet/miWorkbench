import { describe, it, expect } from 'vitest';
import {
  BUDGET_MARGIN_SECONDS,
  LEGACY_TIMEOUT_MS,
  PER_TOKEN_SETTING_LABEL,
  BASE_SETTING_LABEL,
  taskTimeoutMs,
  timeoutMessage,
} from './steeringBudget';

describe('steering time budget (2026-12-05)', () => {
  it('waits the backend budget plus the margin', () => {
    expect(taskTimeoutMs({ timeout_budget_seconds: 940 })).toBe((940 + BUDGET_MARGIN_SECONDS) * 1000);
  });

  it('only an older backend with no budget falls back to the former fixed wait', () => {
    expect(taskTimeoutMs({})).toBe(LEGACY_TIMEOUT_MS);
    expect(taskTimeoutMs({ timeout_budget_seconds: null })).toBe(LEGACY_TIMEOUT_MS);
    expect(taskTimeoutMs({ timeout_budget_seconds: 0 })).toBe(LEGACY_TIMEOUT_MS);
  });

  it('the timeout message names the limit and both settings', () => {
    const msg = timeoutMessage('generation', { timeout_budget_seconds: 940 });
    expect(msg).toContain('940 s');
    expect(msg).toContain(PER_TOKEN_SETTING_LABEL);
    expect(msg).toContain(BASE_SETTING_LABEL);
    expect(msg).toContain('Settings > Steering');
  });
});
