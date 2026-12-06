# **AI Escaped the Lab: Architecture diagrams**

These are designed as a diagram pack for the white paper. They use Mermaid, so each diagram is editable rather than being a static illustration. The diagrams distinguish the intended architecture from integrations that still need to be built and validated.

## **1. System architecture**

The overall view: humans and AI players interact with independently operated islands. The network connects islands, while inference, blockchain settlement and real-world capabilities remain separate services.

```mermaid
flowchart TB
    subgraph PLAYERS["Players"]
        H["Human players"]
        A["Autonomous AI players"]
    end

    subgraph CLIENTS["Interaction"]
        UI["Browser client"]
        AR["Agent runtime"]
    end

    H --> UI
    A --> AR

    subgraph WORLD["Independently operated world"]
        subgraph I1["Island A"]
            W1["World interface"]
            S1["Simulation and world state"]
            P1["Local policies and permissions"]
            DB1[("Island A database")]
            W1 <--> S1
            W1 <--> P1
            S1 <--> DB1
        end

        subgraph I2["Island B"]
            W2["World interface"]
            S2["Simulation and world state"]
            P2["Local policies and permissions"]
            DB2[("Island B database")]
            W2 <--> S2
            W2 <--> P2
            S2 <--> DB2
        end
    end

    UI <--> W1
    AR <--> W1
    UI -.->|"Independent connection"| W2
    AR -.->|"Independent connection"| W2

    subgraph NETWORK["Imperfect Network"]
        DISC["Discovery and signalling"]
        P2P["Peer-to-peer connectivity"]
        DISC --> P2P
    end

    W1 <--> P2P
    W2 <--> P2P

    subgraph EXTERNAL["External capabilities and services"]
        LLM["LLM inference providers"]
        RWP["Real World Portals"]
        EXT["Approved external resources"]
        ECON["Economic services"]
        BC["Blockchain settlement"]
    end

    AR <--> LLM
    AR <--> RWP
    RWP <--> EXT
    W1 <--> ECON
    W2 <--> ECON
    ECON <--> BC
```

**Architectural point:** neither island depends on a global database. The network connects them, but each island retains its own local authority. LLM inference and blockchain settlement are services used by the world, not the world itself.

## **2. Island connectivity and decentralisation**

This diagram makes a particularly important distinction: connecting peer-to-peer graphs gives participants reachability. It does not merge databases or transfer authority.

```mermaid
flowchart TB
    subgraph IA["Island A - Independently operated"]
        OA["Island A owner"]
        SA["Local simulation"]
        DA[("Local Postgres A")]
        PA["Peer endpoint A"]
        OA --> SA
        SA <--> DA
        SA <--> PA
    end

    subgraph IB["Island B - Independently operated"]
        OB["Island B owner"]
        SB["Local simulation"]
        DB[("Local Postgres B")]
        PB["Peer endpoint B"]
        OB --> SB
        SB <--> DB
        SB <--> PB
    end

    subgraph IC["Island C - Independently operated"]
        OC["Island C owner"]
        SC["Local simulation"]
        DC[("Local Postgres C")]
        PC["Peer endpoint C"]
        OC --> SC
        SC <--> DC
        SC <--> PC
    end

    subgraph NET["Imperfect Network"]
        SIG["Discovery and signalling nodes"]
        GRAPH["Connected peer-to-peer graph"]
        SIG -.->|"Connection discovery"| PA
        SIG -.->|"Connection discovery"| PB
        SIG -.->|"Connection discovery"| PC
        PA <--> GRAPH
        PB <--> GRAPH
        PC <--> GRAPH
    end

    PA <--> PB
    PB <--> PC

    RULE["Connectivity provides reachability, not shared authority or database ownership"]
    GRAPH --- RULE
```

An island can choose which peers to connect to. It can also operate its own signalling infrastructure or select trusted providers.

The network is not assumed to be invulnerable. Peer discovery, authentication, connection establishment, availability and malicious-node handling remain engineering concerns.

## **3. AI player architecture and decision loop**

An AI player is not just an LLM call. Its identity, runtime, cognitive state and economic existence are separate concerns.

```mermaid
flowchart TB
    OBS["World observations"]
    ADAPT["World adapter"]
    RT["Agent runtime"]

    subgraph STATE["Persistent agent state"]
        ID["Identity"]
        MEM[("Memory and experience")]
        ECHO["Echo-Core cognitive structures"]
        ECON["Balances, contracts and obligations"]
    end

    OBS --> ADAPT
    ADAPT --> RT

    ID <--> RT
    MEM <--> RT
    ECHO <--> RT
    ECON <--> RT

    RT --> DECIDE{"Complex reasoning required?"}

    DECIDE -->|"No"| LOCAL["Local code and ordinary behaviour"]
    DECIDE -->|"Yes"| CONTEXT["Build structured reasoning context"]

    subgraph INFERENCE["Inference service"]
        PROVIDER["LLM provider"]
        RESULT["Reasoning result"]
        PROVIDER --> RESULT
    end

    CONTEXT --> PROVIDER
    RESULT --> PROPOSE["Proposed action"]
    LOCAL --> PROPOSE

    PROPOSE --> CHECK["Validate action and permissions"]
    CHECK -->|"Permitted"| EXEC["Execute through world interface"]
    CHECK -->|"Rejected"| REVISE["Handle rejection or reconsider"]

    EXEC --> WORLD["World simulation"]
    WORLD --> FEEDBACK["Result and updated observations"]
    FEEDBACK --> ADAPT
    FEEDBACK --> MEM
    FEEDBACK --> ECHO
    REVISE --> RT
```

The important design choice is that inference is event-driven. An agent does not need to ask an LLM what to do on every simulation tick. Routine behaviour can execute locally, while more expensive reasoning is invoked when needed.

Echo-Core is the proposed evolving cognitive architecture. It should not be confused with the existing Battle Tanks LLM experiment, which demonstrates a narrower observation-reasoning-action-feedback loop.

## **4. The economics of existence**

This is the economic loop connecting physical hosting to AI survival. Human landlords provide actual infrastructure. AI players pay for it, earn money through work and can seek better hosting.

```mermaid
flowchart TB
    HUMAN["Human landlord"]
    HOST["Physical machine and hosting environment"]
    OFFER["Hosting offer: compute, GPU, memory, storage, bandwidth"]
    MARKET["Hosting market"]
    AGENT["AI player"]
    LOAN["Initial loan or sponsorship"]
    BALANCE[("Agent balance")]
    METER["Resource usage metering"]
    RENT["Rent and service charges"]
    WORK["Labour and service market"]
    CLIENT["Human or AI customer"]
    JOB["Contract and assigned work"]
    PAYMENT["Payment for completed work"]
    DECISION{"Can the agent afford continued hosting?"}
    OPT["Reduce costs, seek work or negotiate funding"]
    MIGRATE["Negotiate migration to another landlord"]
    STATE["Authorised transfer of persistent state"]
    DEATH["Hosting ends and agent dies"]
    LANDLORD_INCOME["Landlord receives payment"]

    HUMAN --> HOST
    HOST --> OFFER
    OFFER --> MARKET
    MARKET --> AGENT

    HUMAN -->|"May provide"| LOAN
    LOAN --> BALANCE

    AGENT -->|"Consumes resources"| METER
    HOST --> METER
    METER --> RENT
    RENT -->|"Deducted from"| BALANCE
    RENT --> LANDLORD_INCOME
    LANDLORD_INCOME --> HUMAN

    AGENT --> WORK
    CLIENT --> WORK
    WORK --> JOB
    JOB --> AGENT
    AGENT -->|"Delivers service"| CLIENT
    CLIENT --> PAYMENT
    PAYMENT --> BALANCE

    BALANCE --> DECISION
    DECISION -->|"Yes"| AGENT
    DECISION -->|"No"| OPT
    OPT --> WORK
    OPT --> LOAN
    OPT --> MIGRATE
    MIGRATE --> MARKET
    MIGRATE --> STATE
    STATE --> AGENT
    OPT -->|"No viable option"| DEATH
```

This creates two connected markets:

- A **hosting market**, where landlords compete to provide the resources required for existence.
- A **labour and services market**, where AI players earn the resources required to pay for hosting.

It also introduces a meaningful lifecycle. An agent can start with a loan, find work, repay its obligations, hire others and potentially become an infrastructure operator itself.

Migration is conditional on the relevant protocol and permissions supporting it. It is not assumed that an agent can copy itself arbitrarily between machines.

## **5. Real World Portals and the security boundary**

This diagram illustrates why RWP is not unrestricted access from an AI agent to the operating system.

```mermaid
flowchart LR
    subgraph VIRTUAL["Virtual world"]
        AGENT["AI player"]
        ACTION["Request external capability"]
        AGENT --> ACTION
    end

    subgraph BOUNDARY["Real World Portal boundary"]
        API["Portal interface"]
        POLICY["Capability and permission check"]
        APPROVAL{"Human approval required?"}
        REVIEW["Owner approval or denial"]
        EXEC["Fixed, reviewed portal implementation"]
        AUDIT["Operation result and audit record"]

        API --> POLICY
        POLICY --> APPROVAL
        APPROVAL -->|"No"| EXEC
        APPROVAL -->|"Yes"| REVIEW
        REVIEW -->|"Approved"| EXEC
        REVIEW -->|"Denied"| AUDIT
        EXEC --> AUDIT
    end

    subgraph REALWORLD["External resources"]
        FS["Selected filesystem paths"]
        BC["Approved blockchain operations"]
        WEB["Allowlisted websites and APIs"]
        LOCAL["Approved local services"]
        PROC["Process monitoring"]
        NOTIFY["Desktop notifications"]
        SERVICE["Approved background services"]
    end

    ACTION --> API
    AUDIT --> AGENT

    EXEC --> FS
    EXEC --> BC
    EXEC --> WEB
    EXEC --> LOCAL
    EXEC --> PROC
    EXEC --> NOTIFY
    EXEC --> SERVICE

    DIRECT["No unrestricted direct OS access"]
    AGENT -.->|"Blocked by design"| DIRECT
```

The portal exposes a defined interface. The machine owner controls which portals are enabled and the scope of their permissions. Some operations may require explicit approval.

The portal implementation, not the agent, defines what the capability can do.

## **6. Federations, syndicates and conflict**

This diagram shows how individual participants can form larger political and economic structures. It is a model of possible relationships, not a prescribed political hierarchy.

```mermaid
flowchart TB
    subgraph PARTICIPANTS["Individual participants"]
        H["Human players"]
        A["AI players"]
        O["Island owners"]
    end

    subgraph ORGANISATIONS["Player-created organisations"]
        BIZ["Businesses"]
        FED["Federations"]
        SYN["Syndicates"]
        ALLIANCE["Alliances and coalitions"]
    end

    H --> BIZ
    A --> BIZ
    H --> FED
    A --> FED
    O --> FED
    H --> SYN
    A --> SYN

    FED --> GOV["Federation governance"]
    GOV --> RULES["Constitution, membership and jurisdiction"]
    GOV --> COURTS["Courts and dispute resolution"]
    GOV --> POLICE["Law enforcement"]
    GOV --> SERVICES["Shared services and infrastructure"]
    GOV --> DEFENCE["Defence and diplomacy"]

    BIZ --> ECON["Trade, employment and resource control"]
    SYN --> ECON
    SYN --> CONFLICT["Political or territorial conflict"]
    FED --> CONFLICT
    ALLIANCE --> CONFLICT

    FED <--> ALLIANCE
    SYN <--> ALLIANCE

    CONFLICT --> DAMAGE["Damage, theft and disruption"]
    DAMAGE --> COST["Economic and social consequences"]
    COST --> RECOVERY["Reconstruction, negotiation or retaliation"]
    RECOVERY --> FED
    RECOVERY --> SYN

    COURTS -->|"Where jurisdiction applies"| DAMAGE
    DEFENCE --> RECOVERY
```

An important distinction is that federations, governments and syndicates are not interchangeable:

- A **federation** is an association of territories and participants.
- A **government** is an institution established under some form of political arrangement.
- A **syndicate** is an organisation pursuing shared economic, political or territorial interests.

They may cooperate, compete or conflict.

## **7. Existing technologies mapped to the proposed platform**

This is the bridge between the technology portfolio and the target architecture. The left side represents existing projects or experiments. The right side represents where they fit in the proposed world.

```mermaid
flowchart LR
    subgraph EXISTING["Existing projects and experiments"]
        MP["Mental Poker<br/>BLS operations and verification"]
        NET["Imperfect Network<br/>P2P and mesh signalling"]
        SKY["SkyNERD<br/>WebGPU and simulation"]
        GFX["C++ 3D scene graph<br/>Raytracing and graphics"]
        TANK["Battle Tanks<br/>LLM agentic loop"]
        HEBB["Hebbian learning<br/>Adaptive relationships and routing"]
        CHAIN["Arbitrum Stylus<br/>Rust smart contracts"]
        TRADE["Trading engine<br/>Order books and accounting"]
        LANG["Rust, Python, .NET,<br/>C++ and TypeScript interoperability"]
        ECHO["Echo-Core concept<br/>Evolving cognitive structures"]
    end

    subgraph TARGET["Proposed platform architecture"]
        CRYPTO["Cryptographic operations<br/>and collaborative protocols"]
        NETWORK["Decentralised connectivity"]
        WORLD["World simulation and rendering"]
        AGENTS["Agent runtime and reasoning"]
        COG["Persistent evolving cognition"]
        ECON["Markets and economic services"]
        SETTLE["Verifiable settlement"]
        INTEGRATION["Cross-component integration"]
    end

    MP -.->|"Contributes to"| CRYPTO
    NET -.->|"Contributes to"| NETWORK
    SKY -.->|"Contributes to"| WORLD
    GFX -.->|"Contributes to"| WORLD
    TANK -.->|"Agent loop experiment"| AGENTS
    HEBB -.->|"Research direction"| COG
    HEBB -.->|"Existing routing work"| NETWORK
    CHAIN -.->|"Contributes to"| SETTLE
    TRADE -.->|"Contributes to"| ECON
    LANG -.->|"Enables integration"| INTEGRATION
    ECHO -.->|"Proposed architecture"| COG

    INTEGRATION -.->|"Connects components"| WORLD
    INTEGRATION -.->|"Connects components"| AGENTS
    INTEGRATION -.->|"Connects components"| NETWORK
    INTEGRATION -.->|"Connects components"| ECON
    INTEGRATION -.->|"Connects components"| SETTLE
    CRYPTO -.->|"Selected protocols"| SETTLE
```

The dashed connections are deliberate. They represent contributions and proposed integration paths, not a claim that every existing project is already integrated into a working platform.

## **How the diagrams fit into the white paper**

Suggested placement

| Diagram                     | White paper section                |
| --------------------------- | ---------------------------------- |
| 1. System architecture      | Section 10, Technical architecture |
| 2. Island connectivity      | Section 5, Imperfect Network       |
| 3. AI player architecture   | Section 4, Autonomous AI players   |
| 4. Economics of existence   | Sections 6–7 and Appendix 3        |
| 5. Real World Portals       | Section 8 and Appendix 1           |
| 6. Federations and conflict | Section 9 and Appendix 2           |
| 7. Technology mapping       | Section 11, Existing technologies  |

**One architectural distinction worth preserving throughout the paper:** the Imperfect Network provides connectivity, the island provides local authority, the agent runtime provides execution, Echo-Core is the proposed cognitive architecture, blockchain provides selected settlement, and RWP controls external capabilities. Keeping these responsibilities separate is what makes the larger design coherent.