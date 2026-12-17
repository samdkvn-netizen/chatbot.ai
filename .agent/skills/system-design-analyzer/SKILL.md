---
name: system-design-analyzer
description: Evaluates, architects, and stress-tests software system designs for scalability, reliability, latency, security, and maintainability. Use when the user asks to design a system from scratch, review an existing architecture, identify bottlenecks, choose between architectural patterns, or prepare a technical design document (RFC/ADR).
---

# System Design Analyzer

Analyze and architect software systems systematically—balancing functional requirements, non-functional constraints, operational complexity, and cost.

## Analysis Framework

### 1. Clarify Requirements & Constraints
Establish the problem boundaries before proposing components:
- **Functional Requirements**: Core user/system capabilities (top 3–5 flows).
- **Non-Functional Requirements**:
  - Scale (DAU/MAU, QPS/RPS, read/write ratio, data volume & growth).
  - Latency & Throughput targets (p50, p95, p99).
  - Availability & Durability (SLA, RPO, RTO).
  - Consistency model (strong vs. eventual consistency).
  - Budget, team size, and compliance/security constraints.

### 2. High-Level Architecture & Data Flow
- Identify core components: Clients/Edge, API Gateway/Load Balancer, Compute/Services, Storage/Databases, Caching, Messaging/Queues, and Observability.
- Trace the critical **read path**, **write path**, and **async/background path**.
- Justify architectural style (modular monolith vs. microservices, event-driven vs. request-response) based on team size and coupling—avoid over-engineering.

### 3. Deep-Dive & Bottleneck Analysis
Evaluate every critical link for failure modes and scaling limits:
- **Compute**: Stateless vs. stateful, horizontal autoscaling, cold starts, connection pooling.
- **Data & Storage**: Partitioning/sharding keys, indexing, hot-key mitigation, replication lag.
- **Caching**: Cache-aside vs. write-through, TTLs, cache stampede protection, invalidation strategy.
- **Async & Resilience**: Rate limiting, backpressure, circuit breakers, timeouts, idempotency, dead-letter queues (DLQ).
- **Security**: AuthN/AuthZ boundaries, encryption in transit/at rest, input sanitization, secret management.

### 4. Trade-off Matrix
Every architectural decision has a cost. Explicitly compare alternatives using:
- **Pros / Benefits**
- **Cons / Risks**
- **Operational Overhead**
- **When to Revisit (Evolution Trigger)**

## Output Format

Structure architectural reviews and designs cleanly:

```markdown
## 1. Requirements & Assumptions
- Functional: ...
- Non-Functional (Scale, Latency, Availability): ...

## 2. Proposed Architecture
<Concise component breakdown + Mermaid diagram if helpful>

## 3. Critical Data Flows
- **Write Path**: ...
- **Read Path**: ...

## 4. Bottlenecks, Failure Modes & Mitigations
| Component | Risk / Bottleneck | Mitigation |
| :--- | :--- | :--- |
| ... | ... | ... |

## 5. Key Trade-offs & Recommendations
- Decision, alternatives considered, and why this fits current constraints.
```
