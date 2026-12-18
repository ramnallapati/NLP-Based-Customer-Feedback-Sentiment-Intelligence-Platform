
# Project Risk Register

| Risk | Impact | Mitigation |
|---|---|---|
| Imbalanced dataset | High | Class weights and sampling |
| Noisy feedback | Medium | Robust preprocessing |
| Missing labels | High | Data quality validation |
| Overfitting | High | Cross-validation and regularization |
| Model drift | High | Monitor prediction distribution |
| Slow inference | High | Batching and optimization |
| Database failures | High | Connection management and backups |
| Unauthorized access | Critical | JWT and RBAC |
| Data leakage | Critical | Proper train/test separation |
| Model version mismatch | High | Model registry and versioning |
| Sensitive customer data | Critical | Access controls and data minimization |
| Deployment failure | High | CI/CD and health checks |

## Risk Management Process

1. Identify risks.
2. Evaluate probability.
3. Evaluate business impact.
4. Assign mitigation.
5. Monitor throughout development.
6. Review risks before deployment.
