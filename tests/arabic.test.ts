import { describe, expect, it } from 'vitest';
import { containsNormalized, normalizeArabic, rawTokens, stem, tokenize } from '../src/shared/arabic';

describe('Arabic normalisation', () => {
  it('strips diacritics, tatweel and bidi marks', () => {
    expect(normalizeArabic('التَّعَلُّم')).toBe('التعلم');
    expect(normalizeArabic('كـــتاب')).toBe('كتاب');
    expect(normalizeArabic('\u200fمريم\u200e')).toBe('مريم');
  });

  it('unifies alef, ya and ta-marbuta variants', () => {
    expect(normalizeArabic('إنتاج')).toBe('انتاج');
    expect(normalizeArabic('آلة')).toBe('اله');
    expect(normalizeArabic('مدرسة')).toBe('مدرسه');
    expect(normalizeArabic('مستشفى')).toBe('مستشفي');
  });

  it('converts Arabic-Indic digits', () => {
    expect(normalizeArabic('عام ٢٠٢٤')).toBe('عام 2024');
    expect(normalizeArabic('٧ مليار')).toBe('7 مليار');
  });

  it('drops question and comma punctuation variants', () => {
    expect(normalizeArabic('إيه، يعني؟')).toBe('ايه, يعني?');
  });
});

describe('tokenisation', () => {
  it('removes stopwords in MSA and Egyptian', () => {
    expect(tokenize('ايه هو التعلم العميق')).not.toContain('ايه');
    expect(tokenize('ايه هو التعلم العميق')).toContain('تعلم');
  });

  it('stems only when a real word remains', () => {
    expect(stem('والتعلم')).toBe('تعلم');
    expect(stem('بيانات')).toBe('بيان');
    expect(stem('هو')).toBe('هو');
  });

  it('keeps numbers and latin tokens', () => {
    const tokens = rawTokens('MapReduce 2004');
    expect(tokens).toContain('mapreduce');
    expect(tokens).toContain('2004');
  });
});

describe('containsNormalized', () => {
  it('matches across diacritic and alef differences', () => {
    expect(containsNormalized('نظامٌ حسابيّ', 'نظام حسابي')).toBe(true);
    expect(containsNormalized('إجابة', 'اجابه')).toBe(true);
    expect(containsNormalized('لا شيء', 'شيء اخر')).toBe(false);
  });
});
