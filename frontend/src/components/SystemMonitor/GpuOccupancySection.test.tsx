/**
 * The occupancy panel shows memory other apps hold on a shared card (2026-12-17:
 * miServer's served model was read as miWorkbench's idle worker).
 *
 * MUTATION CONTROLS: drop the occupied_by_others branch -> "Occupied" fails;
 * drop the other_processes list -> "pid 3369363" fails; call no API -> both fail.
 */
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';

const getGpuStatus = vi.fn();
vi.mock('../../api/system', () => ({ getGpuStatus: () => getGpuStatus() }));

import { GpuOccupancySection } from './GpuOccupancySection';

const NOT_THIS_APP = 'not miWorkbench: another pod or app';

describe('GpuOccupancySection', () => {
  it('marks a card another app occupies and lists its process', async () => {
    getGpuStatus.mockResolvedValue({
      card_count: 1,
      reason: null,
      cards: [{
        uuid: 'GPU-abc', name: 'a card',
        memory: { total_mib: 24576, used_mib: 21402, free_mib: 3174 },
        in_use: true, in_use_by: ['1 compute process(es) not attributable'],
        other_processes: [{ pid: 3369363, used_mib: 21402, owner: NOT_THIS_APP }],
        foreign_memory_mib: 21402, foreign_memory_reason: null, occupied_by_others: true,
      }],
    });
    render(<GpuOccupancySection />);
    expect(await screen.findByText('Occupied by another app')).toBeTruthy();
    expect(screen.getByText(/pid 3369363: 21402 MiB/)).toBeTruthy();
    expect(screen.getByText(/21402 MiB of 24576 MiB/)).toBeTruthy();
    expect(getGpuStatus).toHaveBeenCalledTimes(1);
  });

  it('reads a free card as free', async () => {
    getGpuStatus.mockResolvedValue({
      card_count: 1, reason: null,
      cards: [{
        uuid: 'GPU-def', name: 'b card',
        memory: { total_mib: 24576, used_mib: 0, free_mib: 24576 },
        in_use: false, in_use_by: [], other_processes: [],
        foreign_memory_mib: 0, foreign_memory_reason: null, occupied_by_others: false,
      }],
    });
    render(<GpuOccupancySection />);
    expect(await screen.findByText('Free')).toBeTruthy();
  });

  it('never reads an unknown card as free', async () => {
    getGpuStatus.mockResolvedValue({
      card_count: 1, reason: null,
      cards: [{
        uuid: 'GPU-ghi', name: 'c card',
        memory: { total_mib: 24576, used_mib: 0, free_mib: 24576 },
        in_use: false, in_use_by: [], other_processes: null,
        foreign_memory_mib: null, foreign_memory_reason: 'NVML could not list', occupied_by_others: null,
      }],
    });
    render(<GpuOccupancySection />);
    expect(await screen.findByText('Unknown')).toBeTruthy();
    expect(screen.queryByText('Free')).toBeNull();
  });
});
