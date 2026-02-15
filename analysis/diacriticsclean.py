import os
import xml.etree.ElementTree as ET
import unicodedata
import re
import json
UNDISPUTED = {
    'Romans': '06-romans.xml',
    '1 Corinthians': '07-1corinthians.xml',
    '2 Corinthians': '08-2corinthians.xml',
    'Galatians': '09-galatians.xml',
    'Philippians': '11-philippians.xml',
    '1 Thessalonians': '13-1thessalonians.xml',
    'Philemon': '18-philemon.xml',
}
def getwords(filepath):
    tree = ET.parse(filepath)
    root = tree.getroot()
    words = []
    for node in root.iter('Node'):
        utxt = node.get('Unicode')
        if utxt and len(list(node)) == 0:
            words.append(utxt)
    return words

def cleanpunct(word):
    return word.rstrip('.,;·:!?—)⸁⸂⸃⸀').lstrip('(⸁⸂⸃⸀')

def stripdiacritics(word):
    nfd = unicodedata.normalize('NFD', word)
    stripped = ''.join(c for c in nfd if not unicodedata.combining(c))
    return unicodedata.normalize('NFC', stripped).lower()

def main():
    allwords = []
    for name, filename in UNDISPUTED.items():
        filepath = os.path.join(SBLGNTDIR, filename)
        words = getwords(filepath)
        allwords.extend(words)
    wordsclean = [cleanpunct(w).lower() for w in allwords]
    wordsclean = [w for w in wordsclean if w]
    uniquewith = set(wordsclean)
    wordsnodiac = [stripdiacritics(cleanpunct(w)) for w in allwords]
    wordsnodiac = [w for w in wordsnodiac if w]
    uniquewithout = set(wordsnodiac)
    collapsemap = {}
    for worig, wstripped in zip(wordsclean, wordsnodiac):
        if wstripped not in collapsemap:
            collapsemap[wstripped] = set()
        collapsemap[wstripped].add(worig)
    ambiguous = {k: v for k, v in collapsemap.items() if len(v) > 1}
    affectedtoks = sum(1 for w in wordsnodiac if w in ambiguous)
    from collections import Counter
    wordfreq = Counter(wordsnodiac)
    freqambig = [(form, originals, wordfreq[form])
                      for form, originals in ambiguous.items()]
    freqambig.sort(key=lambda x: x[2], reverse=True)
    grammarex = []
    for form, originals, freq in freqambig[:30]:
        origsorted = sorted(originals)
        grammarex.append({
            'collapsed_form': form,
            'frequency': freq,
            'original_forms': origsorted,
            'n_originals': len(origsorted),
        })

    # if 'η' in ambiguous:
    #     pass

    # if 'ο' in ambiguous:
    #     pass

    # if 'ει' in ambiguous:
    #     pass

    # if 'ου' in ambiguous:
    #     pass

    # if 'τι' in ambiguous:
    #     pass

    # if 'τις' in ambiguous:
    #     pass

    iotapairs = []
    for form, originals in ambiguous.items():
        for orig in originals:
            if 'ᾳ' in orig or 'ῃ' in orig or 'ῳ' in orig:
                nonsub = [o for o in originals if o != orig
                           and 'ᾳ' not in o and 'ῃ' not in o and 'ῳ' not in o]
                if nonsub:
                    iotapairs.append((form, orig, nonsub, wordfreq[form]))
    seen = set()
    for form, subform, nonsubforms, freq in sorted(iotapairs, key=lambda x: x[3], reverse=True):
        if form not in seen:
            seen.add(form)
            if len(seen) >= 15:
                break
    totalgramaffected = 0
    grammarforms = set()
    if 'η' in ambiguous: grammarforms.add('η')
    if 'ο' in ambiguous: grammarforms.add('ο')
    if 'ει' in ambiguous: grammarforms.add('ει')
    if 'ου' in ambiguous: grammarforms.add('ου')
    if 'τι' in ambiguous: grammarforms.add('τι')
    if 'τις' in ambiguous: grammarforms.add('τις')
    grammarforms.update(seen)
    for form in grammarforms:
        totalgramaffected += wordfreq.get(form, 0)
    output = {
        'uniquewith': len(uniquewith),
        'uniquewithout': len(uniquewithout),
        'vocabulary_reduction_pct': round((len(uniquewith) - len(uniquewithout)) / len(uniquewith) * 100, 1),
        'ambiguous_forms': len(ambiguous),
        'affectedtoks': affectedtoks,
        'affectedpct': round(affectedtoks / len(wordsnodiac) * 100, 1),
        'grammarex': grammarex[:30],
    }
    outpath = os.path.join(os.path.dirname(__file__), 'diacriticscleanresults.json')
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2)

if __name__ == '__main__':
    main()