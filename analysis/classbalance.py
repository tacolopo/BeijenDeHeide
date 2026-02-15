import os
import sys
import json
import xml.etree.ElementTree as ET
import unicodedata
import re
import warnings
import numpy as np
UNDISPUTED = {
    'Romans': '06-romans.xml', '1 Corinthians': '07-1corinthians.xml',
    '2 Corinthians': '08-2corinthians.xml', 'Galatians': '09-galatians.xml',
    'Philippians': '11-philippians.xml', '1 Thessalonians': '13-1thessalonians.xml',
    'Philemon': '18-philemon.xml',
}
DISPUTED = {
    'Ephesians': '10-ephesians.xml', 'Colossians': '12-colossians.xml',
    '2 Thessalonians': '14-2thessalonians.xml', '1 Timothy': '15-1timothy.xml',
    '2 Timothy': '16-2timothy.xml', 'Titus': '17-titus.xml',
    'Hebrews': '19-hebrews.xml',
}

NONPAULINENT = {
    'James': '20-james.xml', '1 Peter': '21-1peter.xml',
    '2 Peter': '22-2peter.xml', '1 John': '23-1john.xml',
    '2 John': '24-2john.xml', '3 John': '25-3john.xml', 'Jude': '26-jude.xml',
}
NONPAULINEAF = {
    '1 Clement': '001-i_clement_OGL.txt',
    'Ignatius to Ephesians': '003-ignatius-ephesians_OGL.txt',
    'Ignatius to Magnesians': '004-ignatius-magnesians_OGL.txt',
    'Ignatius to Trallians': '005-ignatius-trallians_OGL.txt',
    'Ignatius to Romans': '006-ignatius-romans_OGL.txt',
    'Ignatius to Philadelphians': '007-ignatius-philadelphians_OGL.txt',
    'Ignatius to Smyrnaeans': '008-ignatius-smyrnaeans_OGL.txt',
    'Ignatius to Polycarp': '009-ignatius-polycarp_OGL.txt',
    'Barnabas': '012-barnabas_OGL.txt',
}
NONPAULINE = {**NONPAULINENT, **NONPAULINEAF}

def readxml(filepath):
    tree = ET.parse(filepath)
    root = tree.getroot()
    words = []
    for node in root.iter('Node'):
        utxt = node.get('Unicode')
        if utxt and len(list(node)) == 0:
            words.append(utxt)
    return ' '.join(words)

def readplain(filepath):
    words = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(' ', 1)
            if len(parts) == 2 and re.match(r'^\d+\.\d+$', parts[0]):
                words.append(parts[1])
            else:
                words.append(line)
    return ' '.join(words)

def loadepistles():
    epistles = {}
    ntgroups = {**UNDISPUTED, **DISPUTED, **NONPAULINENT}
    for name, filename in ntgroups.items():
        filepath = os.path.join(SBLGNTDIR, filename)
        if os.path.exists(filepath):
            epistles[name] = readxml(filepath)
    for name, filename in NONPAULINEAF.items():
        filepath = os.path.join(APOSTOLICDIR, filename)
        if os.path.exists(filepath):
            epistles[name] = readplain(filepath)
    return epistles

def stripaccents(text):
    normtext = unicodedata.normalize('NFD', text)
    proctext = ''.join(c for c in normtext if not unicodedata.combining(c))
    return unicodedata.normalize('NFC', proctext)

def strippunct(text, exceptions=None):
    if exceptions is None:
        exceptions = set()
    excpattern = ''.join(re.escape(char) for char in exceptions)
    allowpat = rf"[^α-ωΑ-Ω\s{excpattern}]"
    return re.sub(allowpat, '', text)

def cleantext(text, exceptions=None):
    cleaned = stripaccents(text)
    cleaned = strippunct(cleaned, exceptions)
    cleaned = cleaned.lower()
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def chunktext(text, delimiters={".", ";"}, maxwords=100):
    splitpat = f"[{''.join(re.escape(d) for d in delimiters)}]"
    sentences = re.split(splitpat, text)
    chunks, curchunk, curwords = [], '', 0
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        sentwords = len(sentence.split())
        if curwords + sentwords <= maxwords:
            if curchunk:
                curchunk += ' '
            curchunk += sentence
            curwords += sentwords
        else:
            chunks.append(curchunk.strip())
            curchunk = sentence
            curwords = sentwords
    if curchunk:
        chunks.append(curchunk.strip())
    return chunks

def getchunks(epistles, paulinenames, impostornames):
    paulinechunks = []
    impostorchunks = []
    for name in paulinenames:
        if name not in epistles:
            continue
        for chunk in chunktext(epistles[name], maxwords=100):
            cleaned = cleantext(chunk)
            if len(cleaned.split()) >= 20:
                paulinechunks.append(cleaned)
    for name in impostornames:
        if name not in epistles:
            continue
        for chunk in chunktext(epistles[name], maxwords=100):
            cleaned = cleantext(chunk)
            if len(cleaned.split()) >= 20:
                impostorchunks.append(cleaned)
    return paulinechunks, impostorchunks
def gettituschunks(epistles):
    tituschunks = []
    for chunk in chunktext(epistles['Titus'], maxwords=100):
        cleaned = cleantext(chunk)
        if len(cleaned.split()) >= 20:
            tituschunks.append(cleaned)
    return tituschunks

def predicttitus(paulinechunks, impostorchunks, tituschunks, nruns=3, labels=None):
    from keras.models import Sequential
    from keras.layers import Embedding, LSTM, Dense, Bidirectional
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.optimizers import Adam
    allchunks = paulinechunks + impostorchunks
    if labels is None:
        y = np.array([1] * len(paulinechunks) + [0] * len(impostorchunks))
    else:
        y = np.array(labels)
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(allchunks + tituschunks)
    vocabsz = len(tokenizer.word_index) + 1
    trainseq = tokenizer.texts_to_sequences(allchunks)
    titusseq = tokenizer.texts_to_sequences(tituschunks)
    maxlen = max(max(len(s) for s in trainseq), max(len(s) for s in titusseq))
    Xtrain = pad_sequences(trainseq, maxlen=maxlen, padding='post')
    Xtitus = pad_sequences(titusseq, maxlen=maxlen, padding='post')
    paulineprobsall = []
    for run in range(nruns):
        model = Sequential()
        model.add(Embedding(input_dim=vocabsz, output_dim=64, input_length=maxlen))
        model.add(Bidirectional(LSTM(units=32, dropout=0.2)))
        model.add(Dense(units=2, activation='softmax'))
        model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])
        model.fit(Xtrain, y, epochs=20, batch_size=16, verbose=0)
        preds = model.predict(Xtitus, verbose=0)
        paulineprobsall.append(preds[:, 1])
    avgprobs = np.mean(paulineprobsall, axis=0)
    return float(np.mean(avgprobs))

def main():
    epistles = loadepistles()
    paulinechunks, impostorchunks = getchunks(epistles, UNDISPUTED.keys(), NONPAULINE.keys())
    tituschunks = gettituschunks(epistles)
    np.random.seed(42)
    npauline = len(paulinechunks)
    targetfracs = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    sweepresults = []
    for targetfrac in targetfracs:
        nimpostorneeded = int(npauline * (1.0 / targetfrac - 1.0))
        nimpostorneeded = min(nimpostorneeded, len(impostorchunks))
        idx = np.random.choice(len(impostorchunks), size=nimpostorneeded, replace=False)
        sampledimpostors = [impostorchunks[i] for i in sorted(idx)]
        actualfrac = npauline / (npauline + len(sampledimpostors))
        total = npauline + len(sampledimpostors)
        titusprob = predicttitus(paulinechunks, sampledimpostors, tituschunks, nruns=3)
        sweepresults.append({
            'target_pauline_frac': targetfrac,
            'actual_pauline_frac': round(actualfrac, 3),
            'npauline': npauline,
            'nimpostor': len(sampledimpostors),
            'titusprob': round(titusprob * 100, 1),
        })
    for r in sweepresults:
        diff = r['titusprob'] - r['actual_pauline_frac'] * 100
    nimpostorold = 153
    idx = np.random.choice(len(impostorchunks), size=nimpostorold, replace=False)
    sampledimpostors = [impostorchunks[i] for i in sorted(idx)]
    actualfrac = npauline / (npauline + len(sampledimpostors))
    titusprobmatched = predicttitus(paulinechunks, sampledimpostors, tituschunks, nruns=5)
    allchunks = paulinechunks + impostorchunks
    ntotal = len(allchunks)
    randlabelresults = []
    for labelfrac in [0.43, 0.65]:
        npositive = int(ntotal * labelfrac)
        labels = [1] * npositive + [0] * (ntotal - npositive)
        randresults = []
        for trial in range(3):
            np.random.shuffle(labels)
            titusprob = predicttitus(
                paulinechunks, impostorchunks, tituschunks, nruns=1,
                labels=labels)
            randresults.append(titusprob * 100)

        meanprob = np.mean(randresults)
        randlabelresults.append({
            'labelfrac': labelfrac,
            'trials': [round(r, 1) for r in randresults],
            'mean': round(meanprob, 1),
            'base_rate': round(labelfrac * 100, 1),
            'difference_pp': round(meanprob - labelfrac * 100, 1),
        })
    allresults = {
        'metadata': {
            'paulinechunks': len(paulinechunks),
            'impostorchunks': len(impostorchunks),
            'tituschunks': len(tituschunks),
            'pauline_epistles': list(UNDISPUTED.keys()),
            'impostor_epistles': list(NONPAULINE.keys()),
        },
        'test_a_balance_sweep': sweepresults,
        'test_b_matched_balance': {
            'npauline': npauline,
            'n_impostor_sampled': nimpostorold,
            'actual_pauline_frac': round(npauline / (npauline + nimpostorold), 3),
            'titusprob': round(titusprobmatched * 100, 1),
            'comparison': {
                'old_corpus_65pct_balance': 53.4,
                'new_corpus_43pct_balance': 30.9,
                'new_corpus_65pct_balance': round(titusprobmatched * 100, 1),
            }
        },
        'test_c_random_labels': randlabelresults,
    }
    outpath = os.path.join(os.path.dirname(__file__), 'classbalanceresults.json')
    with open(outpath, 'w') as f:
        json.dump(allresults, f, indent=2)

if __name__ == '__main__':
    main()