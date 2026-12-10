# reports/

The report and the presentations. Every team member contributes.

The report is worth 20% of the grade. The course grades these points:

- a description of the advanced topic,
- a description of the use case,
- a description of the implementation,
- an analysis of the results across several iterations,
- code and configuration of good quality,
- a contribution from every member (the professors can grade members differently).

```
reports/
├─ report/   the report, 8 pages at most
└─ slides/   the seminar and final presentations (8 minutes plus 3 minutes of questions each)
```

## Report outline (8 pages)

| Section | Pages | Main writer |
|---|---|---|
| Use case and SMART goals | 1 | P4 |
| Advanced topic: distillation and quantization (theory) | 1.5 | P2 |
| Data and detection (counting) | 1.5 | P1 |
| Platform: API, OTA, CI/CD, cloud | 1.5 | P3 |
| Monitoring, drift, closed loop | 1.5 | P4 |
| Iteration results and discussion | 1 | everyone |

Each person writes their section and reviews someone else's.

## Seminar slides (first iteration)

The seminar covers the advanced topic, the SMART goals and the baseline implementation (iteration 1). To prepare:

- [ ] 8 minutes of content and 3 minutes of questions.
- [ ] A demo or a screenshot of the baseline (iteration 1).
- [ ] The known limits: the size of the test sets and the little data from real phone photos.

## Final presentation

- [ ] Quantitative results across all iterations (counting, species, abstention, size, latency).
- [ ] A demo of the closed loop: simulated drift, alert, retraining, promotion gate, release, rollback.
- [ ] Enough theory to serve as exam material, since the advanced topic must be explained in depth.
