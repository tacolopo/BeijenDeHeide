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
    'Hebrews': '19-hebrews.xml',
}
NONPAULINENT = {
    'James': '20-james.xml',
    '1 Peter': '21-1peter.xml',
    '2 Peter': '22-2peter.xml',
    '1 John': '23-1john.xml',
    '2 John': '24-2john.xml',
    '3 John': '25-3john.xml',
    'Jude': '26-jude.xml',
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
RESULTS = {}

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
        else:
            pass

    for name, filename in NONPAULINEAF.items():
        filepath = os.path.join(APOSTOLICDIR, filename)
        if os.path.exists(filepath):
            epistles[name] = readplain(filepath)
        else:
            pass

    return epistles

def stripaccents(text):
    normtext = unicodedata.normalize('NFD', text)
    proctext = ''.join(c for c in normtext if not unicodedata.combining(c))
    proctext = unicodedata.normalize('NFC', proctext)
    return proctext

def strippunct(text, exceptions=None):
    if exceptions is None:
        exceptions = set()
    excpattern = ''.join(re.escape(char) for char in exceptions)
    allowpat = rf"[^α-ωΑ-Ω\s{excpattern}]"
    proctext = re.sub(allowpat, '', text)
    return proctext

def cleantext(text, exceptions=None):
    cleaned = stripaccents(text)
    cleaned = strippunct(cleaned, exceptions)
    cleaned = cleaned.lower()
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def chunktext(text, delimiters={".", ";"}, maxwords=100):
    splitpat = f"[{''.join(re.escape(d) for d in delimiters)}]"
    sentences = re.split(splitpat, text)
    chunks = []
    curchunk = ''
    curwords = 0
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

def diacriticstest(epistles):
    allpaulinenames = list(UNDISPUTED.keys()) + list(DISPUTED.keys())
    allpaulinetext = ' '.join(epistles[name] for name in allpaulinenames if name in epistles)
    undisputedtext = ' '.join(epistles[name] for name in UNDISPUTED.keys() if name in epistles)
    results = {}

    for label, text in [("Undisputed Pauline corpus", undisputedtext),
                         ("Full Pauline corpus", allpaulinetext)]:
        origtokens = text.split()
        origunique = set(origtokens)
        cleaned = cleantext(text)
        clntokens = cleaned.split()
        clnunique = set(clntokens)
        formmap = {}
        for token in origtokens:
            clntok = cleantext(token)
            if clntok and clntok.strip():
                if clntok not in formmap:
                    formmap[clntok] = set()
                formmap[clntok].add(token)

        ambiguous = {k: v for k, v in formmap.items() if len(v) > 1}
        totaltokens = len(origtokens)
        uniquebefore = len(origunique)
        uniqueafter = len(clnunique)
        vocabreduction = uniquebefore - uniqueafter
        vocabredpct = (vocabreduction / uniquebefore) * 100
        ambigforms = set(ambiguous.keys())
        affectedcount = sum(1 for t in clntokens if t in ambigforms)
        affectedpct = (affectedcount / len(clntokens)) * 100
        results[label] = {
            'totaltokens': totaltokens,
            'unique_before': uniquebefore,
            'unique_after': uniqueafter,
            'vocabreduction': vocabreduction,
            'vocabredpct': round(vocabredpct, 1),
            'ambiguous_forms': len(ambiguous),
            'affectedtoks': affectedcount,
            'affectedpct': round(affectedpct, 1),
        }

    text = undisputedtext
    formmap = {}
    for token in text.split():
        clntok = cleantext(token)
        if clntok and clntok.strip():
            if clntok not in formmap:
                formmap[clntok] = set()
            formmap[clntok].add(token)
    ambiguous = {k: v for k, v in formmap.items() if len(v) > 1}
    sortedambig = sorted(ambiguous.items(), key=lambda x: len(x[1]), reverse=True)
    examples = []
    for clnform, originals in sortedambig[:25]:
        example = f"  '{clnform}' ← {sorted(originals)}"
        examples.append({'cleaned': clnform, 'originals': sorted(list(originals))})
    results['examples'] = examples

    breathingex = []
    for clnform, originals in sortedambig:
        origlist = sorted(originals)
        for i in range(len(origlist)):
            for j in range(i+1, len(origlist)):
                w1nfd = unicodedata.normalize('NFD', origlist[i])
                w2nfd = unicodedata.normalize('NFD', origlist[j])
                w1base = ''.join(c for c in w1nfd if not unicodedata.combining(c))
                w2base = ''.join(c for c in w2nfd if not unicodedata.combining(c))
                if w1base == w2base and origlist[i] != origlist[j]:
                    breathingex.append((origlist[i], origlist[j], clnform))

    results['breathingex'] = [(w1, w2, c) for w1, w2, c in breathingex[:15]]
    results['total_breathing_pairs'] = len(breathingex)
    RESULTS['diacritics'] = results
    return results

def kfoldtest(epistles):
    from keras.models import Sequential
    from keras.layers import Embedding, LSTM, Dense, Bidirectional
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from sklearn.model_selection import KFold, GroupKFold, StratifiedGroupKFold
    chunks = []
    labels = []
    groups = []
    for name in UNDISPUTED.keys():
        if name not in epistles:
            continue
        text = epistles[name]
        epistlechunks = chunktext(text, delimiters={".", ";"}, maxwords=100)
        for chunk in epistlechunks:
            cleaned = cleantext(chunk)
            if len(cleaned.split()) >= 20:
                chunks.append(cleaned)
                labels.append(1)
                groups.append(name)

    for name in NONPAULINE.keys():
        if name not in epistles:
            continue
        text = epistles[name]
        epistlechunks = chunktext(text, delimiters={".", ";"}, maxwords=100)
        for chunk in epistlechunks:
            cleaned = cleantext(chunk)
            if len(cleaned.split()) >= 20:
                chunks.append(cleaned)
                labels.append(0)
                groups.append(name)

    from collections import Counter
    groupcounts = Counter(groups)
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(chunks)
    sequences = tokenizer.texts_to_sequences(chunks)
    vocabsz = len(tokenizer.word_index) + 1
    maxlen = max(len(s) for s in sequences)
    X = pad_sequences(sequences, maxlen=maxlen, padding='post')
    y = np.array(labels)
    grouparr = np.array(groups)
    EMBEDDIM = 64
    LSTMUNITS = 32
    DROPOUT = 0.2
    LR = 0.001
    EPOCHS = 15
    BATCHSZ = 16
    def mkmodel():
        model = Sequential()
        model.add(Embedding(input_dim=vocabsz, output_dim=EMBEDDIM, input_length=maxlen))
        model.add(Bidirectional(LSTM(units=LSTMUNITS, dropout=DROPOUT)))
        model.add(Dense(units=2, activation='softmax'))
        from tensorflow.keras.optimizers import Adam
        model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=LR), metrics=['accuracy'])
        return model

    kfold = KFold(n_splits=5, shuffle=True, random_state=43)
    kfoldscores = []
    kfoldleakage = []
    for foldidx, (trainidx, testidx) in enumerate(kfold.split(X)):
        traingroups = set(grouparr[trainidx])
        testgroups = set(grouparr[testidx])
        overlap = traingroups & testgroups
        kfoldleakage.append({
            'fold': foldidx + 1,
            'train_epistles': sorted(traingroups),
            'test_epistles': sorted(testgroups),
            'overlap': sorted(overlap),
            'overlap_count': len(overlap),
        })
        model = mkmodel()
        model.fit(X[trainidx], y[trainidx], epochs=EPOCHS, batch_size=BATCHSZ, verbose=0)
        _, acc = model.evaluate(X[testidx], y[testidx], verbose=0)
        kfoldscores.append(acc)

    kfoldmean = np.mean(kfoldscores)
    kfoldstd = np.std(kfoldscores)
    uniquegroups = list(set(groups))
    nsplitsgrp = min(5, len(uniquegroups))
    gkfold = GroupKFold(n_splits=nsplitsgrp)
    gkfoldscores = []
    gkfoldinfo = []
    for foldidx, (trainidx, testidx) in enumerate(gkfold.split(X, y, groups=grouparr)):
        traingroups = set(grouparr[trainidx])
        testgroups = set(grouparr[testidx])
        overlap = traingroups & testgroups
        gkfoldinfo.append({
            'fold': foldidx + 1,
            'train_epistles': sorted(traingroups),
            'test_epistles': sorted(testgroups),
            'overlap': sorted(overlap),
        })
        model = mkmodel()
        model.fit(X[trainidx], y[trainidx], epochs=EPOCHS, batch_size=BATCHSZ, verbose=0)
        _, acc = model.evaluate(X[testidx], y[testidx], verbose=0)
        gkfoldscores.append(acc)

    gkfoldmean = np.mean(gkfoldscores)
    gkfoldstd = np.std(gkfoldscores)
    results = {
        'total_chunks': len(chunks),
        'paulinechunks': sum(1 for l in labels if l == 1),
        'non_pauline_chunks': sum(1 for l in labels if l == 0),
        'vocabsz': vocabsz,
        'kfoldscores': [round(s, 4) for s in kfoldscores],
        'kfoldmean': round(kfoldmean, 4),
        'kfoldstd': round(kfoldstd, 4),
        'groupkfold_scores': [round(s, 4) for s in gkfoldscores],
        'groupkfold_mean': round(gkfoldmean, 4),
        'groupkfold_std': round(gkfoldstd, 4),
        'accuracy_drop_pct': round((kfoldmean - gkfoldmean) * 100, 1),
        'kfold_leakage': kfoldleakage,
        'groupkfold_folds': gkfoldinfo,
        'chunks_per_epistle': dict(groupcounts),
        'hyperparameters': {
            'embdim': EMBEDDIM, 'lstmunits': LSTMUNITS,
            'dropout': DROPOUT, 'lr': LR, 'epochs': EPOCHS, 'batch_size': BATCHSZ,
        },
    }
    RESULTS['kfold'] = results
    return results, tokenizer, X, y, grouparr, vocabsz, maxlen

def corpustest(epistles):
    from keras.models import Sequential
    from keras.layers import Embedding, LSTM, Dense, Bidirectional
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    EMBEDDIM = 64
    LSTMUNITS = 32
    DROPOUT = 0.2
    LR = 0.001
    EPOCHS = 20
    BATCHSZ = 16
    configs = {
        'Baseline (7 undisputed)': {
            'pauline': list(UNDISPUTED.keys()),
            'nonpauline': list(NONPAULINE.keys()),
        },
        'Expanded (+Col, +2Thess, +Eph)': {
            'pauline': list(UNDISPUTED.keys()) + ['Colossians', '2 Thessalonians', 'Ephesians'],
            'nonpauline': list(NONPAULINE.keys()),
        },
        'Only 4 longest undisputed': {
            'pauline': ['Romans', '1 Corinthians', '2 Corinthians', 'Galatians'],
            'nonpauline': list(NONPAULINE.keys()),
        },
    }
    targetepistle = 'Titus'
    targettext = epistles.get(targetepistle, '')
    results = {}

    for cfgname, config in configs.items():
        chunks = []
        labels = []
        for name in config['pauline']:
            if name not in epistles:
                continue
            text = epistles[name]
            for chunk in chunktext(text, maxwords=100):
                cleaned = cleantext(chunk)
                if len(cleaned.split()) >= 20:
                    chunks.append(cleaned)
                    labels.append(1)

        for name in config['nonpauline']:
            if name not in epistles:
                continue
            text = epistles[name]
            for chunk in chunktext(text, maxwords=100):
                cleaned = cleantext(chunk)
                if len(cleaned.split()) >= 20:
                    chunks.append(cleaned)
                    labels.append(0)

        tituschunks = []
        for chunk in chunktext(targettext, maxwords=100):
            cleaned = cleantext(chunk)
            if len(cleaned.split()) >= 20:
                tituschunks.append(cleaned)

        tokenizer = Tokenizer()
        tokenizer.fit_on_texts(chunks + tituschunks)
        vocabsz = len(tokenizer.word_index) + 1
        trainseq = tokenizer.texts_to_sequences(chunks)
        titusseq = tokenizer.texts_to_sequences(tituschunks)
        maxlen = max(max(len(s) for s in trainseq), max(len(s) for s in titusseq))
        Xtrain = pad_sequences(trainseq, maxlen=maxlen, padding='post')
        Xtitus = pad_sequences(titusseq, maxlen=maxlen, padding='post')
        ytrain = np.array(labels)
        paulineprobsruns = []
        nruns = 3
        for run in range(nruns):
            model = Sequential()
            model.add(Embedding(input_dim=vocabsz, output_dim=EMBEDDIM, input_length=maxlen))
            model.add(Bidirectional(LSTM(units=LSTMUNITS, dropout=DROPOUT)))
            model.add(Dense(units=2, activation='softmax'))
            from tensorflow.keras.optimizers import Adam
            model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=LR), metrics=['accuracy'])
            model.fit(Xtrain, ytrain, epochs=EPOCHS, batch_size=BATCHSZ, verbose=0)
            predictions = model.predict(Xtitus, verbose=0)
            paulineprobs = predictions[:, 1]
            paulineprobsruns.append(paulineprobs)
        avgprobs = np.mean(paulineprobsruns, axis=0)
        overallpct = np.mean(avgprobs) * 100
        chunkspauline = np.sum(avgprobs > 0.5)
        results[cfgname] = {
            'pauline_training_set': config['pauline'],
            'training_chunks': len(chunks),
            'tituschunks': len(tituschunks),
            'titus_pauline_probability': round(overallpct, 1),
            'titus_chunks_pauline': int(chunkspauline),
            'titus_chunk_probs': [round(float(p), 3) for p in avgprobs],
        }

    RESULTS['corpus_sensitivity'] = results
    return results

def paramratio(nsamples, vocabsz):
    configs = [
        ("Conservative (embed=64, lstm=32)", 64, 32),
        ("Moderate (embed=128, lstm=64)", 128, 64),
        ("Large (embed=256, lstm=128)", 256, 128),
    ]
    results = {}

    for name, embdim, lstmunits in configs:
        embedparams = vocabsz * embdim
        lstmparamsdir = 4 * lstmunits * (embdim + lstmunits + 1)
        bilstmparams = 2 * lstmparamsdir
        denseparams = (2 * lstmunits) * 2 + 2
        totalparams = embedparams + bilstmparams + denseparams
        ratio = totalparams / nsamples
        results[name] = {
            'embdim': embdim,
            'lstmunits': lstmunits,
            'embedparams': embedparams,
            'bilstmparams': bilstmparams,
            'denseparams': denseparams,
            'totalparams': totalparams,
            'nsamples': nsamples,
            'ratio': round(ratio, 0),
        }
    RESULTS['parameter_ratio'] = results
    return results

def main():
    epistles = loadepistles()
    RESULTS['word_counts'] = {name: len(epistles[name].split()) for name in epistles}
    diacriticstest(epistles)
    kfoldresults, tokenizer, X, y, groups, vocabsz, maxlen = kfoldtest(epistles)
    corpustest(epistles)
    paramratio(nsamples=len(X), vocabsz=vocabsz)
    outpath = os.path.join(os.path.dirname(__file__), 'experimentresults.json')
    with open(outpath, 'w') as f:
        json.dump(RESULTS, f, indent=2, default=str)
    return RESULTS

if __name__ == '__main__':
    main()
