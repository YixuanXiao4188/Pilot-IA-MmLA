Nested Stage1 model persistence

The new model-code-freeze-v2 snapshot adds I/O that saves the actual already-fitted inner-fold and outer-test Stage1 model objects. It records exact input-row order and identities, source/time bindings, feature hashes, model hashes, and outer-person/source exclusion metadata. No fitting policy, feature inventory, hyperparameters, thresholds, seeds, or numbers of actual model fits changed. The previous model-code-freeze archive and438-test receipt are preserved.

New fingerprint: 5787b276ec8182c51d688ec5e7d81edb8d913a397afd83f17af6e627c3390493

Full test receipt: testresults.json
