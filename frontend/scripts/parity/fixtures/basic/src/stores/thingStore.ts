import { create } from 'zustand';
import { thingsApi } from '../api/things';

interface ThingState {
  renameThing: (id: string, name: string) => Promise<void>;
  /** A store action nothing calls: NOT mounted. */
  toggleThing: (id: string) => Promise<void>;
}

export const useThingStore = create<ThingState>()(() => ({
  renameThing: async (id: string, name: string) => {
    await thingsApi.rename(id, name);
  },
  toggleThing: async (id: string) => {
    await thingsApi.toggle(id, 'enable');
  },
}));
