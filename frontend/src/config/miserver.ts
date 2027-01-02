// Where miServer's admin UI lives, for links that send the operator there (ENH-019 070: arming a barrier probe to
// steer is decided in miServer, never here). Set VITE_MISERVER_UI_URL at build time; unset, the page names miServer
// in plain text and links nowhere, because a guessed address would send the operator to the wrong installation.

/** miServer's admin UI base URL, or `null` when none is configured. */
export function miserverUiUrl(
  raw: string | undefined = import.meta.env.VITE_MISERVER_UI_URL as string | undefined
): string | null {
  const value = (raw ?? '').trim();
  return value ? value : null;
}

export const MISERVER_UI_URL = miserverUiUrl();
