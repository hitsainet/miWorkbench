import { lazy, Suspense } from 'react';
import { thingsApi } from './api/things';
import { useThingStore } from './stores/thingStore';
import { Mounted } from './components/Mounted';

const Lazy = lazy(() => import('./components/LazyPanel'));

export function App() {
  const { renameThing } = useThingStore();
  return (
    <Suspense fallback={null}>
      <button onClick={() => void thingsApi.archive('t1')}>Archive</button>
      <button onClick={() => void renameThing('t1', 'new')}>Rename</button>
      <Mounted />
      <Lazy />
    </Suspense>
  );
}
