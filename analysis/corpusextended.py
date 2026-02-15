import os
import sys
import xml.etree.ElementTree as ET
import unicodedata
import re
import json
import warnings
import numpy as np
UNDISPUTED = {
    'Romans': '06-romans.xml',
    '1 Corinthians': '07-1corinthians.xml',
    '2 Corinthians': '08-2corinthians.xml',
    'Galatians': '09-galatians.xml',
    'Philippians': '11-philippians.xml',
    '1 Thessalonians': '13-1thessalonians.xml',
    'Philemon': '18-philemon.xml',
}
DISPUTED = {
    'Ephesians': '10-ephesians.xml',
    'Colossians': '12-colossians.xml',
    '2 Thessalonians': '14-2thessalonians.xml',
    '1 Timothy': '15-1timothy.xml',
    '2 Timothy': '16-2timothy.xml',
    'Titus': '17-titus.xml',
}
NONPAULINE = {
    'Hebrews': '19-hebrews.xml',
    'James': '20-james.xml',
    '1 Peter': '21-1peter.xml',
    '2 Peter': '22-2peter.xml',
    '1 John': '23-1john.xml',
    '2 John': '24-2john.xml',
    '3 John': '25-3john.xml',
    'Jude': '26-jude.xml',
}

def readxml(filepath):
    tree = ET.parse(filepath)
    root = tree.getroot()
    words = []
    for node in root.iter('Node'):
        utxt = node.get('Unicode')
        if utxt and len(list(node)) == 0:
            words.append(utxt)
    return ' '.join(words)

def loadepistles():
    epistles = {}
    allgroups = {**UNDISPUTED, **DISPUTED, **NONPAULINE}
    for name, filename in allgroups.items():
        filepath = os.path.join(SBLGNTDIR, filename)
        if os.path.exists(filepath):
            epistles[name] = readxml(filepath)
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

def classify(epistles, paulinenames, nonpaulinenames, targetname, nruns=5, epochs=30):
    from keras.models import Sequential
    from keras.layers import Embedding, LSTM, Dense, Bidirectional
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    chunks, labels = [], []
    for name in paulinenames:
        if name not in epistles:
            continue
        for chunk in chunktext(epistles[name], maxwords=100):
            cleaned = cleantext(chunk)
            if len(cleaned.split()) >= 15:
                chunks.append(cleaned)
                labels.append(1)

    for name in nonpaulinenames:
        if name not in epistles:
            continue
        for chunk in chunktext(epistles[name], maxwords=100):
            cleaned = cleantext(chunk)
            if len(cleaned.split()) >= 15:
                chunks.append(cleaned)
                labels.append(0)

    targetchunks = []
    for chunk in chunktext(epistles[targetname], maxwords=100):
        cleaned = cleantext(chunk)
        if len(cleaned.split()) >= 10:
            targetchunks.append(cleaned)

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(chunks + targetchunks)
    vocabsz = len(tokenizer.word_index) + 1

    trainseq = tokenizer.texts_to_sequences(chunks)
    targetseq = tokenizer.texts_to_sequences(targetchunks)
    maxlen = max(max(len(s) for s in trainseq), max(len(s) for s in targetseq))
    Xtrain = pad_sequences(trainseq, maxlen=maxlen, padding='post')
    Xtarget = pad_sequences(targetseq, maxlen=maxlen, padding='post')
    ytrain = np.array(labels)

    allprobs = []
    for run in range(nruns):
        model = Sequential()
        model.add(Embedding(input_dim=vocabsz, output_dim=64, input_length=maxlen))
        model.add(Bidirectional(LSTM(units=32, dropout=0.2)))
        model.add(Dense(units=2, activation='softmax'))
        from tensorflow.keras.optimizers import Adam
        model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])
        model.fit(Xtrain, ytrain, epochs=epochs, batch_size=16, verbose=0)
        preds = model.predict(Xtarget, verbose=0)
        allprobs.append(preds[:, 1])

    avgprobs = np.mean(allprobs, axis=0)
    return {
        'avg_pauline_prob': round(float(np.mean(avgprobs)) * 100, 1),
        'chunks_pauline': int(np.sum(avgprobs > 0.5)),
        'total_chunks': len(targetchunks),
        'chunk_probs': [round(float(p), 3) for p in avgprobs],
        'training_chunks': len(chunks),
        'pauline_training': sum(labels),
        'non_pauline_training': len(labels) - sum(labels),
    }

def main():
    epistles = loadepistles()
    nonpauline = list(NONPAULINE.keys())
    configs = {
        '1. Baseline (7 undisputed)': list(UNDISPUTED.keys()),
        '2. +Colossians only': list(UNDISPUTED.keys()) + ['Colossians'],
        '3. +Col +2Thess +Eph': list(UNDISPUTED.keys()) + ['Colossians', '2 Thessalonians', 'Ephesians'],
        '4. +All disputed except Titus': list(UNDISPUTED.keys()) + ['Colossians', '2 Thessalonians', 'Ephesians', '1 Timothy', '2 Timothy'],
        '5. Only 4 longest undisputed': ['Romans', '1 Corinthians', '2 Corinthians', 'Galatians'],
        '6. Only 3 shortest undisputed': ['Philippians', '1 Thessalonians', 'Philemon'],
    }
    targets = ['Titus', '1 Timothy', '2 Timothy', 'Colossians', 'Ephesians']

    results = {}
    for cfgname, paulineset in configs.items():
        cfgresults = {}
        for target in targets:
            if target in paulineset:
                cfgresults[target] = {'status': 'in_training_set'}
                continue
            res = classify(epistles, paulineset, nonpauline, target, nruns=5, epochs=30)
            cfgresults[target] = res
        results[cfgname] = cfgresults
    for cfgname in configs:
        titusres = results[cfgname].get('Titus', {})
        if titusres.get('status') == 'in_training_set':
            continue
    outpath = os.path.join(os.path.dirname(__file__), 'corpussensitivityresults.json')
    with open(outpath, 'w') as f:
        json.dump(results, f, indent=2, default=str)
if __name__ == '__main__':
    main()
