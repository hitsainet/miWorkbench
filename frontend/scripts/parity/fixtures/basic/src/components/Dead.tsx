import { fetchAPI } from '../api/client';

/** Defined and imported by nothing (TokenizationPreview's situation): NOT mounted. */
export function Dead() {
  return <button onClick={() => void fetchAPI('/dead/preview', { method: 'POST' })}>Preview</button>;
}
