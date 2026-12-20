import { describe, expect, it } from 'vitest';
import { calibrateThreshold } from '../src/server/evaluate';

describe('refusal calibration', () => {
  it('picks the highest threshold that keeps every answerable question', () => {
    const answerable = [{ confidence: 0.81 }, { confidence: 0.69 }, { confidence: 0.97 }];
    const unanswerable = [{ confidence: 0.41 }, { confidence: 0.2 }];
    const result = calibrateThreshold(answerable, unanswerable);
    expect(result.threshold).toBeLessThan(0.69);
    expect(result.threshold).toBeGreaterThan(0.5);
    expect(result.rule).toBe('max-refusal-without-refusing-answerable');
  });

  it('falls back to balanced accuracy when no threshold keeps every answerable question', () => {
    const answerable = [{ confidence: 0.3 }];
    const unanswerable = [{ confidence: 0.9 }, { confidence: 0.1 }];
    const result = calibrateThreshold(answerable, unanswerable);
    expect(result.rule).toBe('balanced-accuracy');
    expect(result.threshold).toBeGreaterThan(0);
  });
});
