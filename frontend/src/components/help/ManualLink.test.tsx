/**
 * The link's sr-only "(opens in a new tab)" is position:absolute. With no positioned ancestor it is placed
 * against the page, not the scroll box it sits in, so inside the J-Lens panel's scroll region it grew the
 * DOCUMENT past the viewport and scrolling the page showed a white band under the dark surface (2026-12-15).
 * `relative` on the link keeps it inside the link. jsdom has no layout, so this pins the class.
 *
 * MUTATION CONTROL: drop `relative` from ManualLink's className -> red.
 */
import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { ManualLink } from './ManualLink';

describe('ManualLink', () => {
  it('is the positioned ancestor of its own sr-only text', () => {
    render(<ManualLink page="jlens" label="Manual" testId="ml" />);
    const link = screen.getByTestId('ml');
    expect(link.className.split(/\s+/)).toContain('relative');
    expect(link.querySelector('.sr-only')?.parentElement).toBe(link);
  });
});
