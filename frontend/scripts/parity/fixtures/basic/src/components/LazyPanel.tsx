import { fetchAPI } from '../api/client';

export default function LazyPanel() {
  return <button onClick={() => void fetchAPI('/lazy/run', { method: 'PUT' })}>Run</button>;
}
