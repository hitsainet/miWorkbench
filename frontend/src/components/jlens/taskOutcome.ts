/**
 * A J-space task that RETURNED WITHOUT BUILDING (ENH-014 PW3c).
 *
 * A cooperatively cancelled task does not raise: it returns `{status: "cancelled", detail}`,
 * which Celery reports as SUCCESS. The J-lens poll routes already answer that as a FAILURE
 * (`returned_without_building` in `endpoints/jlens.py`), but `GET /models/tasks/{id}`, which
 * the fit and intervention cards poll, passes the SUCCESS through. Read as success, a
 * cancelled fit said "Fitted" and an intervention rendered a verdict over a payload with no
 * trials in it. Mirrors `RETURNED_WITHOUT_BUILDING` in the backend.
 */

const RETURNED_WITHOUT_BUILDING = ['skipped', 'cancelled', 'failed'];

/** The reason text when `result` is such a return, else null. */
export function returnedWithoutBuilding(result: unknown): string | null {
  if (!result || typeof result !== 'object') return null;
  const r = result as { status?: unknown; detail?: unknown; reason?: unknown };
  if (typeof r.status !== 'string' || !RETURNED_WITHOUT_BUILDING.includes(r.status)) return null;
  const why = typeof r.detail === 'string' ? r.detail : typeof r.reason === 'string' ? r.reason : '';
  return `The task returned without building: ${r.status}${why ? ` (${why})` : ''}.`;
}
