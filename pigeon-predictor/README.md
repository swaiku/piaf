# pigeon-predictor/

Python package that wraps the models. Owner: P2. There is no code yet.

It hides the models behind one simple interface, so the API, the notebooks and the tests all call the same thing. It is also the reference for what the mobile app must compute: if the phone and this package disagree on the same image, that is a bug.

```
pigeon-predictor/
├─ src/pigeon_predictor/
│  ├─ models/      implementations (detector, classifier, full pipeline)
│  ├─ protocols/   the shared interface ("Model") that every implementation follows
│  └─ assets/      model artifacts (downloaded from a release, not stored in Git)
├─ tests/
└─ pyproject.toml  to write
```

## Interface decisions to make

- A main class that can predict on an image, report the loaded model version and read the manifest.
- A prediction returns the pigeon count and, for each pigeon, a box, a class among the four, a confidence and an abstention flag.
- The abstention threshold comes from the manifest, not from the code.

## To do

- [ ] Define the `Model` protocol and the output structure, with P3 for the API and P4 for telemetry.
- [ ] Load a release from a local folder or from the bucket, checking the manifest's SHA-256 values.
- [ ] Build the pipeline: detector, crops, classifier, then the abstention threshold.
- [ ] Support PyTorch (the reference), ONNX and TFLite so outputs can be compared with the phone.
- [ ] Tests: exported outputs against PyTorch on fixed images, an image with no pigeon, an image with many pigeons, an invalid image.
- [ ] Expose the classifier embedding, which `monitoring/` needs for drift detection.
- [ ] Publish it as an installable package that the API depends on (a uv workspace dependency).
