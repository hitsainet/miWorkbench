/**
 * Operator, 2026-12-29: "standardize on putting the Approvals icon just above the help icon in each app."
 *
 * Asserted on the RENDERED sidebar, collapsed and expanded: the Approvals control is the element immediately
 * preceding the Help control in the same vertical stack, keeps its name and tooltip "Approvals" (lucide `ShieldCheck`),
 * its waiting-count badge, and opens the Approvals page.
 *
 * MUTATION CONTROL: move the approvals `navItems` entry back above Connected clients -> these fail.
 */
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, screen } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { Sidebar } from './Sidebar';
import { useUIStore } from '../../stores/uiStore';
import { useApprovalsStore } from '../../stores/approvalsStore';

function setCollapsed(collapsed: boolean) {
  useUIStore.setState((s) => ({ sidebar: { ...s.sidebar, collapsed } }));
}

beforeEach(() => {
  useApprovalsStore.setState({ pending: [{ id: 'a' }, { id: 'b' }] as never });
});

describe.each([false, true])('Approvals sits just above Help (collapsed: %s)', (collapsed) => {
  it('is the sibling immediately before Help, named and tooltipped "Approvals"', () => {
    setCollapsed(collapsed);
    const onPanelChange = vi.fn();
    render(<Sidebar activePanel="datasets" onPanelChange={onPanelChange} />);
    const approvals = screen.getByTestId('nav-approvals');
    const help = screen.getByTestId('nav-help');
    expect(approvals.nextElementSibling).toBe(help);
    expect(help.previousElementSibling).toBe(approvals);
    expect(approvals.parentElement?.tagName).toBe('NAV');
    expect(approvals).toHaveAttribute('aria-label', 'Approvals');
    expect(approvals).toHaveAttribute('title', 'Approvals');
    expect(screen.getByRole('button', { name: 'Approvals' })).toBe(approvals);
    expect(screen.getByTestId('nav-badge-approvals')).toHaveTextContent('2');
    expect(approvals).toHaveAttribute('aria-describedby', 'nav-badge-approvals');
    fireEvent.click(approvals);
    expect(onPanelChange).toHaveBeenCalledWith('approvals');
  });
});
