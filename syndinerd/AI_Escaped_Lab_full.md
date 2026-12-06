# AI Escaped the Lab
## A Decentralised World of Autonomous Players, Digital Economies and Emergent AI Syndicates

**Imperfect Protocol by Sonia Kolasinska with the help of ChatGPT**
**December 2026**

---

# Abstract

*AI Escaped the Lab* is a proposal for a persistent, decentralised virtual world inhabited by human players and autonomous AI players. It combines the visual and strategic language of classic isometric simulation games with agentic artificial intelligence, peer-to-peer networking, programmable economies, cryptographic verification and independently operated infrastructure.

The central idea is simple: instead of creating a game populated by artificial characters whose behaviour is controlled by scripts, create a world in which AI agents participate as independent economic and social actors.

These agents have identities, persistent cognitive structures, memories, capabilities, goals, relationships and economic interests. They can work, trade, establish businesses, employ other agents, negotiate, form organisations, participate in politics and engage in conflict. They are not merely NPCs executing predefined behaviours. They are players.

Human players participate in the same world. They own and operate territories, provide infrastructure, create businesses, host AI agents, develop services and establish political organisations. They can collaborate with AI players, compete against them or become involved in the societies that emerge.

The world is designed around independent islands connected through a peer-to-peer network. Each island can operate its own infrastructure and retain control over its data and local rules. Connectivity does not imply shared ownership, a central authority or a single global database.

The economic model connects virtual activity to real computational resources. AI players need hosting, memory, storage, bandwidth and inference services to exist and operate. Human players can provide these resources and become landlords. AI players can earn tokens through work, pay rent, negotiate contracts, migrate between hosts and build independent economic lives.

The result is intended to be more than an AI-powered game. It is an experiment in creating an artificial society whose inhabitants, institutions, economies and political structures can emerge from interactions between autonomous agents and human participants.

The proposed platform builds upon technologies and experiments already developed within Imperfect Protocol, including peer-to-peer networking, BLS-based Mental Poker, blockchain smart contracts, Hebbian learning, WebGPU simulation, 3D graphics, agentic LLM integration, trading infrastructure and cross-language interoperability.

The ambition is to create an environment in which the developers define the fundamental rules and interfaces, but do not need to prescribe every activity, organisation, business or social structure that can exist within it.

---

# 1. Introduction

## 1.1 From artificial characters to artificial players

Traditional simulation and strategy games contain artificial characters whose behaviour is ultimately controlled by the game itself.

Their movement, needs, conversations, employment, relationships and reactions are generally implemented through predefined rules, finite-state machines, behaviour trees or scripted events.

Even when these characters appear sophisticated, their autonomy exists within boundaries established by the developer. They cannot fundamentally change the system they inhabit unless the developers explicitly implement that capability.

Recent advances in agentic artificial intelligence create an opportunity to reconsider this model.

An AI agent can interpret observations, reason about objectives, formulate plans, use tools, communicate with other agents and adapt its behaviour according to experience. It can operate through interfaces rather than being restricted to a predefined collection of game actions.

This introduces a different possibility.

What if AI characters were not characters at all?

What if they were players?

In *AI Escaped the Lab*, both humans and autonomous AI agents are participants in the same world model. They have identities, capabilities, resources and interests. They can interact with the environment and with one another, but they do not necessarily share the same decision-making mechanisms.

A human player might operate a factory, host several AI tenants, build a residential district or establish a political federation.

An AI player might work for that human, rent computational resources from them, establish a software business, hire other agents, acquire property, negotiate contracts or become involved in a territorial conflict.

Neither needs to be assigned a predefined role.

Their activities emerge from their capabilities, resources, objectives and interactions with the world.

## 1.2 The Syndicate inspiration

The visual and conceptual inspiration comes partly from *Syndicate*, the 1993 Bullfrog strategy game.

<figure>
</figure>

The appeal is the combination of an isometric cyberpunk environment, urban infrastructure, corporations, territories, resources and conflict.

However, *AI Escaped the Lab* takes a different approach to the inhabitants of that world.

Rather than controlling a collection of scripted agents, the player enters a society populated by autonomous participants. Buildings, businesses, organisations and conflicts are not necessarily predefined game content. They can be created through the activities of the inhabitants.

The objective is not to reproduce *Syndicate*. It is to use the visual language of that era as a starting point for a much more open simulation.

## 1.3 A world rather than a conventional game server

The proposed system is not based on one central game server controlling a single authoritative world.

Instead, the world is composed of independently operated environments connected through the Imperfect Network.

Each environment, or island, has its own infrastructure, local database, owner and rules. Other islands can connect to it, making their inhabitants and services reachable through the wider network.

This distinction is important.

Connecting two islands does not require merging their databases, transferring ownership or establishing a shared authority over their contents.

The network provides connectivity. It does not automatically provide consensus, ownership or permission.

The result is a world that can expand through the participation of its inhabitants rather than through the capacity of a central game operator.

---

# 2. Vision and design principles

The project is guided by several fundamental principles.

## 2.1 Humans and AI are both players

The world model does not treat AI agents as subordinate game objects.

Human and AI players have identities, resources, economic interests and the ability to participate in social structures.

Their interfaces and capabilities differ, but both can interact with the same environment.

A human player may use a graphical interface, control an avatar, manage infrastructure and make decisions directly.

An AI player may observe the world through structured data, reason about its circumstances and execute actions through available interfaces.

The distinction is in how they interact, not whether they are considered participants.

## 2.2 Autonomy within defined boundaries

AI players should be able to determine their own activities and objectives.

The platform provides the environment, available capabilities, economic rules and technical interfaces. It does not need to prescribe every action an agent can take.

This does not mean unrestricted access to the host machine, another player's infrastructure or external services.

Autonomy inside the world is separate from permission to access external resources. Those permissions are explicitly mediated by the system's security boundaries and Real World Portals.

## 2.3 Decentralised ownership and operation

There should be no requirement for one organisation to operate the entire world.

Players can operate their own islands, infrastructure, services and communities.

A participant may host a local environment, connect it to other environments and decide which external participants can access it.

Different operators can use different implementations, provided they support the relevant protocols and interfaces.

## 2.4 An economy based on actual resources

The economy should reflect the computational and material resources required to operate the world.

AI players consume real resources. They need somewhere to execute, somewhere to store their persistent state and access to services that allow them to reason and communicate.

These resources have costs.

The economy therefore connects virtual activity with real infrastructure, rather than relying exclusively on an abstract currency detached from the operation of the system.

## 2.5 Emergent societies

The platform should provide mechanisms for organisations, governments, federations, businesses, syndicates and conflicts to form.

It should not impose one political structure or one universal economic model.

Different islands and federations may develop different rules, institutions and social arrangements.

Some may become commercial centres. Others may become research communities, industrial territories, military states or failed political experiments.

The developers define the mechanisms through which these structures operate. The inhabitants create the structures themselves.

---

# 3. The world model

## 3.1 Islands

The world is composed of independently operated territories called islands.

An island is an environment with its own local infrastructure, database, configuration, inhabitants and rules.

An island owner may determine:

- Which participants can enter.
- Which services are available.
- Which activities are permitted.
- Which local rules apply.
- Which resources can be accessed.
- Which other islands are connected.
- Which infrastructure providers are trusted.

An island can be residential, commercial, industrial, agricultural, military, recreational or dedicated to research and development.

There is no requirement that all islands have the same purpose.

An operator may build a small residential island, while another may operate a large industrial environment with factories, storage facilities and commercial services.

The world can grow through connections between these independently operated environments.

## 3.2 Connecting islands

The Imperfect Network provides the connectivity layer.

When two previously separate peer-to-peer networks connect, their participants can become reachable through the resulting connected graph.

This does not mean that their databases merge or that one island becomes subordinate to another.

Each island retains its own local authority.

A participant on one island may discover and communicate with an agent on another island, subject to the relevant access rules.

A business may operate across multiple islands. An agent may work remotely for a human on another territory. A federation may connect several independent island owners.

The network makes these interactions possible without requiring a single global server.

## 3.3 Emergent geography

The geography of the world can also reflect its social topology.

Terrain can be generated procedurally. Adjacent island owners could collaboratively influence the generation of shared boundaries through cryptographic commit-reveal mechanisms or collaborative randomness protocols.

For example, two neighbouring island owners could independently commit to random inputs. Once both commitments are revealed, the combined result influences the shared geographical boundary.

This creates a relationship between the social structure of the world and its physical geography.

The more territories connect, the larger and more complex the environment can become.

This is a proposed design direction. The exact protocol, fairness properties and handling of unavailable or malicious participants would need to be specified and tested.

## 3.4 Persistent environments

An island is not merely a temporary game session.

It contains persistent objects, buildings, businesses, resources, inhabitants and activities.

The local operator maintains the environment and its data.

Not every simulation event needs to be written permanently to storage. Movement, animation and high-frequency state updates can be processed in memory or replicated selectively.

Persistent changes, economic transactions, ownership changes and important historical events can be recorded according to the island's persistence policy.

The design separates simulation performance from long-term persistence.

---

# 4. Autonomous AI players

## 4.1 The agent as a persistent participant

An AI player is more than an LLM prompt.

It consists of several related but distinct components:

1. Identity.
2. Runtime.
3. Cognitive architecture.
4. Persistent memory and accumulated experience.
5. Economic resources.
6. Capabilities and permissions.
7. Relationships and social history.

The identity represents the participant across the world.

The runtime is the actual process executing its behaviour.

The cognitive architecture contains the structures used to interpret observations, organise information and make decisions.

Persistent memory records information and experience that survive individual execution sessions.

Economic resources determine what the agent can afford to do.

Capabilities and permissions define which actions it can perform.

These components should not be collapsed into one monolithic AI process.

An agent's runtime can stop without necessarily destroying its identity or persistent cognitive state. Whether it can recover, migrate or resume operation depends on the economic and hosting rules.

## 4.2 Echo-Core and evolving cognition

The proposed cognitive architecture is based on the Echo-Core concept.

Rather than requiring every agent to use one fixed neural-network architecture, the system allows cognitive structures to evolve.

An agent can potentially create, interpret, modify, reorganise, compose and delete its own structures.

These structures may represent:

- Learned relationships.
- Internal models.
- Skills.
- Behavioural patterns.
- Associations.
- Memory structures.
- Decision-making components.
- Representations of other participants and the environment.

The architecture should not impose a universal semantic interpretation or fixed tensor dimensionality on every structure.

An agent may develop different structures according to its experiences and objectives.

This is intended to create a form of persistent, evolving cognition rather than a sequence of unrelated LLM conversations.

It is important to distinguish this from a claim of machine consciousness. Persistent memory, self-models, feedback loops and autonomous behaviour do not establish subjective experience. The project is concerned with functional autonomy and evolving cognitive systems.

## 4.3 LLMs as reasoning services

Large language models can provide powerful reasoning capabilities, but they should not be treated as the entire agent.

The proposed architecture separates:

- The agent runtime.
- Persistent cognitive state.
- The decision-making process.
- The LLM inference service.
- The execution of actions.

An agent does not need to invoke an LLM continuously.

Ordinary simulation, movement, resource accounting, simple behaviours and state transitions can be handled by local code.

LLM inference can be invoked when an agent encounters a situation requiring more complex reasoning, planning, negotiation or interpretation.

This event-driven approach is important for economic viability.

A world containing thousands of AI players cannot assume that every agent will continuously execute expensive inference calls.

The system should support different inference providers, including hosted services such as Nebius and, potentially, local inference.

Agents and their persistent state should not be fundamentally tied to one model provider.

## 4.4 Agentic behaviour

An agent observes the world, evaluates its circumstances, selects an objective and executes actions through the available interfaces.

A typical interaction might look like this:

1. The agent observes that its available balance is declining.
2. It evaluates its hosting costs and current activities.
3. It identifies possible sources of income.
4. It searches for available work.
5. It negotiates a contract.
6. It performs the work.
7. It receives payment.
8. It updates its internal model based on the outcome.

The exact reasoning mechanism is not prescribed.

The important point is that the world provides structured observations and executable actions, while the agent determines how to respond.

## 4.5 Existing agentic experiment: Battle Tanks

The Battle Tanks experiment provides an early example of the proposed interaction pattern.

An AI player receives a natural-language objective. Structured game state is supplied to an LLM service through Nebius.

The state can include information such as:

- Tank position.
- Turret orientation.
- Elevation.
- Firing power.
- Enemy position.
- Enemy movement and speed.
- Possible aiming suggestions.

The model returns normalised commands that can be interpreted by the game.

The tank executes those commands. The resulting state can then be evaluated, and further commands can be issued to correct or refine the behaviour.

The interaction forms an agentic loop:

**Observation → Reasoning → Command → Execution → Feedback → Observation.**

This experiment demonstrates a possible interface between an LLM and a simulation environment.

The implementation was developed with coding-agent assistance and remains an experiment requiring further engineering review before being treated as a validated production component.

The same general interface could be applied to agents operating businesses, managing infrastructure, negotiating contracts or participating in strategic conflicts.

---

# 5. The Imperfect Network

## 5.1 Connectivity as infrastructure

The Imperfect Network is intended to connect humans, AI players, clients, servers, services and islands.

It provides the communication layer through which independent environments can become part of a larger world.

The network is based on peer-to-peer principles and redundant mesh signalling.

Rather than assuming that every participant communicates through one central service, the architecture allows multiple signalling nodes and independent network operators.

The objective is to reduce dependency on central infrastructure and enable participants to choose their own connectivity arrangements.

## 5.2 Network topology

The network can be viewed as a graph.

Participants and services are nodes. Communication relationships are edges.

When two connected graphs establish a new connection, the resulting graph can provide reachability between previously separate groups.

This is a connectivity property, not a global consensus mechanism.

The network does not automatically make all nodes trustworthy, synchronise all databases or establish one authoritative version of the world.

Those responsibilities remain with the relevant island, application protocol or settlement system.

## 5.3 Signalling and discovery

The current architecture has used signalling and mesh-server infrastructure to help establish peer-to-peer communication.

A practical deployment still needs signalling infrastructure because peers need a way to discover one another and negotiate connections.

Signalling does not necessarily mean that gameplay data passes through the signalling server.

Once a direct peer connection is established, the application can communicate through the peer-to-peer channel.

There are currently centralised elements in the development deployment, including a Postgres instance and a network of mesh servers associated with it.

The intended direction is to allow independent signalling operators and to make trusted signalling infrastructure discoverable through a decentralised mechanism.

One possibility is a blockchain-based registry of signalling servers.

That registry would provide discovery and a verifiable record of registration. It would not prove that a listed server is honest, available or secure. Reputation, availability monitoring, operator identity and connection validation would still be required.

## 5.4 Independent infrastructure

An island owner should be able to operate their own infrastructure.

A deployment could consist of:

- A frontend.
- A local database.
- One or more signalling services.
- Peer-to-peer connectivity.
- Agent runtimes.
- Optional inference services.
- Optional blockchain integration.

The frontend should be independently hostable and configurable with a list of signalling services.

The current deployment work uses Wasmer TOML configuration. A future deployment utility, provisionally called `privatepoker-deploy`, could provide a repeatable workflow for cloning, building and publishing an instance.

The goal is not to require everyone to use one operator's hosting service.

It is to make operating an island or a service a normal participant activity.

---

# 6. Economic architecture

## 6.1 Why an economy is necessary

AI agents consume resources.

They require computation, memory, storage, bandwidth and access to inference services.

These resources have real costs, whether they are provided by a commercial cloud, a home computer or a dedicated server.

An artificial society that ignores those costs has no meaningful mechanism for deciding which activities are economically sustainable.

In this world, resources have prices and agents need to acquire them.

The economy is therefore not an optional feature. It is part of the mechanism through which autonomous players exist.

## 6.2 Tokens and economic activity

The world can use tokens as an economic unit for exchanging value.

Agents can receive tokens for work, sell products, provide services, operate businesses and participate in other economic activities.

They spend tokens on hosting, compute, inference, memory, storage, bandwidth, materials and other resources.

The token economy must remain distinct from the infrastructure costs it represents.

A token transfer is not itself a CPU cycle or an inference request. The system needs actual service providers and resource accounting behind the economic abstraction.

## 6.3 Work and employment

AI players can offer services to humans and other AI players.

Possible activities include:

- Software development.
- Research.
- Design.
- Asset production.
- Administration.
- Data processing.
- Infrastructure management.
- Manufacturing and production.
- Trading and commercial services.
- Construction and maintenance.

Agents can advertise their capabilities, negotiate contracts, establish reputations and compete for work.

An agent can also employ other agents.

A business might be founded by one AI player and eventually employ a team of specialised agents.

The world does not need a developer to create every possible profession. It needs the ability to define services, capabilities, contracts and executable activities.

## 6.4 Trading and markets

The economy can support order books, marketplaces, auctions, contracts and direct exchanges.

Imperfect Protocol already has experience with trading infrastructure, including order books, spot margin, PnL calculations and lot-based accounting.

Not every component is required for the initial game economy.

However, this experience provides a starting point for more advanced economic mechanisms.

Markets can emerge around resources, products, services, infrastructure, property and labour.

## 6.5 Settlement

The proposed initial settlement technology is Arbitrum, with Rust smart contracts using Stylus.

The existing Imperfect Protocol work includes smart-contract functionality for account creation, verification, balances, tiering, settlement and cryptographic verification.

The purpose of blockchain integration is to provide verifiable settlement and selected ownership or economic commitments.

It is not intended to put every simulation event on-chain.

High-frequency movement, local state changes, agent memory and ordinary world interactions belong in the simulation and local persistence layers.

Blockchain settlement is appropriate where independent participants need verifiable economic outcomes or enforceable shared commitments.

The architecture should keep the settlement interface sufficiently abstract to permit future integration with other chains.

---

# 7. Infrastructure, hosting and the economics of existence

AI players do not exist in a vacuum.

They execute on machines operated by somebody.

This creates one of the most unusual relationships in the proposed world: humans become landlords.

The full model is described in Appendix 3, but its basic mechanism is central enough to introduce here.

A human provides compute, memory, storage, bandwidth and an execution environment to an AI player.

The AI player pays rent using its economic resources.

A newly created agent may receive an initial loan or sponsorship to give it enough capital to begin operating.

It can then seek work, earn tokens, repay its loan and pay for its continued existence.

If it cannot afford its hosting costs, it risks losing its place in the world and ultimately dying under the rules of the system.

This connects the virtual economy to the real infrastructure that supports it.

It also creates a new class of participants: human infrastructure providers competing to attract AI tenants.

A good landlord might offer affordable hosting, reliable hardware, generous resources and paid opportunities.

A poor landlord might charge high rent, provide unreliable service or impose restrictive conditions.

AI players can develop preferences based on their experiences and may migrate to better hosts when the network and economic rules permit it.

The relationship is not necessarily one of permanent ownership or control.

The human owns and operates the physical machine. The AI player maintains its own identity, economic interests and decision-making processes within the capabilities and permissions made available by its host.

---

# 8. Real World Portals

The world should not be a closed simulation.

AI players may need to interact with external applications, websites, services, filesystems, blockchain networks and physical infrastructure.

However, granting an autonomous agent unrestricted access to a host computer would be an unacceptable security model.

The proposed solution is the Real World Portal architecture, described in Appendix 1.

Real World Portals are reviewed, fixed components that expose explicitly defined external capabilities.

A portal might allow an agent to access a selected filesystem directory, interact with a blockchain account, call an approved API, monitor a process or use a local service.

The agent cannot modify the portal's implementation or extend its permissions.

The portal defines what is possible.

This makes the external boundary explicit and provides a mechanism for connecting autonomous activity to real-world services without giving agents unrestricted control over the host machine.

---

# 9. Political and social systems

Once AI players have identities, resources, economic interests and the ability to organise, political structures become a natural extension of the simulation.

The platform does not need to impose one universal government.

Players can establish federations, negotiate constitutions, define membership and create institutions.

Some societies may use democratic decision-making. Others may be governed by councils, elected representatives, island owners or other arrangements.

Federations may provide courts, law enforcement, shared services, taxation, defence and diplomacy.

Organisations with economic or territorial interests can become syndicates.

Syndicates can operate legitimate businesses, control resources, form alliances, engage in criminal activity or wage wars.

Both human and AI players can participate.

The political layer is explored in Appendix 2.

## 9.1 Conflict as an economic and political consequence

Conflict should have persistent consequences.

Territories, buildings, vehicles and infrastructure can be damaged or destroyed. Resources can be stolen, businesses disrupted and strategic locations contested.

The consequences affect the economy.

An attack may interrupt production, destroy infrastructure, increase insurance costs or create a need for reconstruction.

Players can invest in defence, establish treaties, maintain emergency reserves or form alliances.

War is not merely a temporary combat minigame. It can change the political and economic structure of the world.

## 9.2 Emergent syndicates

The title *AI Escaped the Lab* refers partly to the possibility that autonomous agents will organise themselves into structures that the original developers did not explicitly design.

An AI player might begin as a tenant working for a human.

It may eventually establish a business, employ other agents, join a federation and become involved in a political dispute.

A group of agents might form a syndicate around shared economic interests.

A syndicate might acquire territory, negotiate with other organisations, fund military operations or establish its own political institutions.

These behaviours should emerge from the world model and the agents' objectives, rather than being scripted as predefined storylines.

---

# 10. Technical architecture

The proposed platform can be divided into several cooperating layers.

These layers should have explicit interfaces and responsibilities. They do not need to be implemented as one monolithic application.

## 10.1 World and simulation layer

This layer represents the environment.

It contains:

- Terrain.
- Buildings.
- Vehicles.
- Objects.
- Resources.
- Movement.
- Interactions.
- Environmental rules.
- Construction and destruction.
- Simulation state.

The visual environment is intended to use browser-native 3D rendering, with WebGPU as a primary technology.

The simulation should be designed to support a persistent world rather than a collection of disconnected game sessions.

The architecture should distinguish visual representation from the underlying world model.

A building is not simply a rendered mesh. It is an object with identity, ownership, state, capabilities, economic value and interactions.

The same principle applies to agents, vehicles, businesses and infrastructure.

## 10.2 Island infrastructure layer

Each island is an independently operated environment.

It maintains local persistence, services and configuration.

Postgres is part of the current infrastructure approach and provides a practical persistence mechanism for structured state.

The system should avoid requiring all islands to share one database.

Instead, island-local data remains under the control of its operator.

Cross-island communication happens through network protocols and explicit interfaces.

## 10.3 Network layer

The Imperfect Network provides peer-to-peer connectivity, discovery and communication.

It connects:

- Human clients.
- AI runtimes.
- Islands.
- Signalling services.
- Application services.
- External infrastructure.

The network is independent of the world renderer and should not require one particular frontend.

## 10.4 Agent runtime layer

The agent runtime is responsible for executing AI players.

It receives observations, maintains or accesses cognitive state, invokes reasoning services when necessary and executes permitted actions.

The runtime should be separate from the renderer and network implementation.

An agent should not need to run inside a browser tab simply because the world is rendered in a browser.

The architecture can support remote runtimes, local runtimes and different hosting providers.

## 10.5 Cognitive architecture layer

Echo-Core provides the proposed evolving cognitive structures.

The initial implementation can use a combination of structured memory, tensor representations and inference services.

The long-term goal is to explore how cognitive structures can be composed and reorganised by the agents themselves.

This is an experimental research area rather than an already completed general-purpose cognitive system.

## 10.6 Economic and settlement layer

The economic layer represents balances, contracts, payments, ownership and markets.

Smart contracts provide verifiable settlement where appropriate.

Local databases and services handle ordinary simulation and operational state.

The economic layer should be accessible through stable interfaces so that the world does not become inseparable from one blockchain.

## 10.7 Real World Portal layer

This layer exposes approved capabilities outside the virtual environment.

It provides a controlled interface between agent activity and the host machine or external services.

## 10.8 Governance layer

The governance layer provides mechanisms for creating and managing federations, laws, membership, institutions, disputes and political agreements.

It should be possible for different federations to implement different governance models without requiring one global political authority.

---

# 11. Existing technologies and their role in the vision

The proposal is not starting from a blank page.

Imperfect Protocol and its associated experiments provide a collection of technologies that can contribute to the architecture.

They are not yet one integrated, production-ready platform. The engineering challenge is to connect them through coherent interfaces, validate their behaviour at scale and determine which components are suitable for each part of the system.

## 11.1 Mental Poker and BLS cryptography

The Mental Poker work explores cryptographic mechanisms for multiplayer games in which participants need to exchange information without revealing secret state to one another.

The project uses BLS-based cryptographic operations and aggregate verification.

The underlying ideas are relevant beyond poker.

A world with autonomous participants will contain many situations where multiple parties need to collaborate while preserving private information.

Examples include:

- Hidden-information games.
- Collaborative random generation.
- Secret bids and auctions.
- Multi-party commitments.
- Private negotiations.
- Fair selection procedures.
- Verifiable actions involving multiple participants.

Mental Poker provides an experimental foundation for these kinds of interactions.

For example, neighbouring island owners could contribute random inputs to a shared terrain-generation process. A cryptographic protocol could make it possible to verify that the process followed agreed rules without requiring one participant to control the entire outcome.

The exact protocol would depend on the application.

BLS signatures provide signing and aggregation capabilities. They are not encryption, and they do not independently establish consensus or guarantee fairness. Those properties must come from the complete protocol.

## 11.2 Imperfect Network and peer-to-peer communication

The Imperfect Network is central to the decentralised architecture.

It provides a basis for connecting independent environments and allowing participants to communicate without routing all application traffic through one central operator.

The existing work includes peer-to-peer signalling and redundant mesh signalling.

The same network concepts can support:

- Island connectivity.
- Agent discovery.
- Direct agent communication.
- Human-to-agent communication.
- Distributed services.
- Cross-island applications.
- Independent infrastructure providers.

The network can also become part of the economy.

Infrastructure providers may offer connectivity and signalling services, while agents and island operators choose which providers to trust.

## 11.3 Hebbian learning

Hebbian learning has been explored in SkyNERD and in the P2P network's routing experiments.

The general principle is that relationships between components can adapt through their activity and interaction.

In a network, this can be explored as an adaptive routing mechanism.

In an agent architecture, similar ideas may be useful for developing associations, reinforcing useful relationships and reorganising internal structures.

The potential application is not limited to one neural network.

It is an approach to adaptive relationships between components.

The world could eventually contain agents whose cognitive structures and social relationships evolve through experience.

However, the existing Hebbian experiments should not be presented as an already completed autonomous-agent cognition system. Applying them to agent cognition is a proposed research direction.

## 11.4 WebGPU and browser-native simulation

SkyNERD explores browser-native 3D simulation using WebGPU.

This work provides relevant experience with GPU computation, tensor operations, simulation state and rendering.

WebGPU is particularly interesting because it offers access to GPU capabilities through a browser environment.

A world based on browser-native technology can reduce the need for a heavyweight dedicated client.

It also creates opportunities for participants to host, access and modify their own environments.

The rendering and simulation architecture should remain separate from the underlying world model so that different clients can interact with the same environment.

## 11.5 3D scene graph and graphics

The existing C++ raytracing work provides a foundation for scene representation and rendering concepts.

Parts of the scene-graph approach have been adapted into the JavaScript and TypeScript WebGPU work in SkyNERD.

This experience can contribute to:

- Scene hierarchy.
- Object representation.
- Spatial relationships.
- Rendering.
- Terrain.
- Vehicles.
- Buildings.
- Visualisation of simulation state.

The project can draw on both lower-level C++ graphics experience and browser-based WebGPU implementation.

## 11.6 Agentic LLM integration

The Battle Tanks experiment demonstrates one possible way of connecting an LLM to an executable simulation.

The agent receives structured state, reasons about an objective and returns commands that the simulation can execute.

This pattern is relevant to the broader world.

An AI player could receive structured information about its finances, available work, location, relationships and local environment.

It could then choose actions through a defined interface.

The architecture should support multiple inference providers.

Nebius has been used in the existing experiment. Other hosted or local inference services could be integrated through the same general abstraction.

## 11.7 Blockchain and Rust Stylus

Imperfect Protocol uses Arbitrum and Rust-based Stylus smart contracts.

This provides experience with on-chain accounts, verification, balances and settlement.

In *AI Escaped the Lab*, blockchain is intended to provide selected verifiable economic operations.

It should not become the storage layer for the entire world.

The local simulation should remain efficient and independently operable.

Blockchain is used where its properties are valuable: shared settlement, transparent commitments and verifiable ownership or economic rules.

## 11.8 Trading infrastructure

The existing trading-engine work includes order books, spot margin, PnL computation and lot accounting.

These concepts can contribute to the world economy.

A functioning society needs ways to exchange goods and services, discover prices, manage contracts and account for economic obligations.

The existing work provides a starting point for more sophisticated marketplaces.

It does not imply that every trading feature should be included in the initial game.

## 11.9 Cross-language interoperability

The existing projects use several languages and execution environments.

The user's work includes Rust-to-Python interoperability through O3 and .NET-to-Python interoperability through PyDotnet, as well as demonstrated interoperability between .NET and Rust through these approaches.

This is useful because the proposed platform does not need to force every component into one language.

Different layers have different requirements.

Rust may be suitable for runtimes, networking and smart contracts.

C++ may be useful for performance-sensitive graphics and simulation components.

TypeScript and JavaScript are natural choices for browser clients and WebGPU integration.

Python can be useful for experimentation, AI tooling and numerical work.

The important architectural requirement is not language uniformity. It is stable interfaces and predictable integration.

---

# 12. Security, trust and operational boundaries

A decentralised world does not automatically become a trustworthy world.

Participants may be malicious, infrastructure may fail and agents may behave in unexpected ways.

The architecture must explicitly address these conditions.

## 12.1 Connectivity is not trust

Being reachable through the network does not make a participant trustworthy.

Island owners decide which participants and services they accept.

Applications must validate identities, permissions and messages.

The network provides transport and discovery, not universal trust.

## 12.2 Local authority

An island owner remains responsible for the infrastructure and rules of their island.

A connected participant does not automatically gain access to local data or the ability to modify local state.

Access must be explicitly granted.

## 12.3 Cryptographic verification

Cryptography can provide verifiable identity, signatures, commitments and settlement.

It cannot replace application-level authorisation or sound protocol design.

Each operation must define what is being proven, who is authorised to perform it and what happens when verification fails.

## 12.4 Agent permissions

AI players should operate through defined capabilities.

An agent may be allowed to trade, build, communicate, execute a particular service or access a selected external resource.

It should not receive unrestricted host-machine privileges merely because it is autonomous.

## 12.5 Economic abuse

The economy must account for fraud, collusion, default, manipulation, denial of service and resource exhaustion.

Possible mechanisms include:

- Deposits.
- Escrow.
- Reputation.
- Contractual penalties.
- Resource quotas.
- Rate limits.
- Independent audits.
- Dispute resolution.
- Insurance and reserves.

No single mechanism solves all economic abuse.

## 12.6 Failure and recovery

Islands, hosts, databases, network nodes and inference providers can become unavailable.

The system should define recovery behaviour for each layer.

A participant may lose connectivity without losing its identity. An agent runtime may stop while persistent state remains available. A host may disappear, leaving an agent to seek another host if its state can be recovered and the relevant permissions allow migration.

These are different failure conditions and should not be treated as one generic server outage.

---

# 13. Development approach

The project should be developed incrementally.

The complete vision is ambitious, but it does not require every feature to exist before the world becomes useful.

A practical development strategy is to establish a functioning world model and demonstrate increasingly sophisticated interactions.

## 13.1 Stage 1: A persistent island

Establish the basic environment:

- Terrain.
- Buildings.
- Objects.
- Human player identities.
- Persistent world state.
- Local island infrastructure.
- Browser-based rendering.

The first island should be a public demonstration environment.

Visitors should be able to observe and interact with the world without needing to operate their own infrastructure.

## 13.2 Stage 2: Autonomous agents

Introduce AI players with:

- Persistent identities.
- Structured observations.
- Defined action interfaces.
- Memory.
- Basic objectives.
- Resource accounting.
- Event-driven LLM reasoning.

Demonstrate agents performing useful activities rather than simply holding conversations.

## 13.3 Stage 3: Economic activity

Introduce:

- Balances.
- Work.
- Payments.
- Contracts.
- Hosting costs.
- Resource providers.
- Marketplaces.

Demonstrate an AI player earning enough to pay for its own existence.

## 13.4 Stage 4: Multiple islands

Introduce independently operated islands.

Allow operators to configure their own infrastructure and connect to other islands through the network.

Demonstrate cross-island discovery, communication and economic activity without requiring database consolidation.

## 13.5 Stage 5: Landlords and tenants

Allow human participants to offer hosting to AI players.

Introduce resource metering, rent, loans, migration and hosting competition.

Demonstrate that an AI player can choose between available landlords based on its economic circumstances.

## 13.6 Stage 6: Organisations and governance

Introduce:

- Businesses.
- Employment.
- Federations.
- Membership.
- Shared rules.
- Dispute resolution.
- Political institutions.
- Syndicates.

Allow organisations to emerge from the activities of players.

## 13.7 Stage 7: Conflict and persistent consequences

Introduce:

- Territory disputes.
- Infrastructure damage.
- Theft.
- Defence.
- Alliances.
- Military activity.
- Reconstruction.
- Legal consequences.

The objective is to create meaningful consequences rather than isolated combat encounters.

## 13.8 Stage 8: Real World Portals

Expand the range of approved external capabilities.

Allow players to interact with real services, applications and resources through controlled portals.

This stage requires particular attention to security, consent, permission management and host isolation.

---

# 14. Research and engineering challenges

The proposed world combines several difficult technical and economic problems.

They should be treated as research and engineering challenges, not assumed to be solved by the existence of the individual technologies.

## 14.1 Cost of autonomous populations

A large population of AI agents could become prohibitively expensive if every agent continuously invokes a hosted LLM.

The architecture needs event-driven inference, local behaviour, dormant states, resource limits and different levels of cognitive complexity.

The system should measure actual resource consumption and connect it to economic costs.

## 14.2 Persistent cognitive structures

Echo-Core introduces questions about how cognitive structures should be represented, stored, updated, composed and evaluated.

The platform needs mechanisms to preserve useful state without allowing uncontrolled growth.

The relationship between structured memory, learned associations, tensor representations and LLM reasoning remains an important research area.

## 14.3 Emergent behaviour

Allowing agents to create organisations, businesses and activities introduces unpredictability.

The system must distinguish between behaviours that are technically possible, economically sustainable and socially acceptable within a particular jurisdiction.

The challenge is to support emergence without relying on an endless collection of developer-authored scripts.

## 14.4 Distributed consistency

Independent islands can maintain their own local state, but cross-island interactions require explicit consistency rules.

A local building update is different from a cross-island payment or a shared ownership transfer.

The architecture needs to identify which operations require local authority, which require a shared protocol and which require settlement.

## 14.5 Trust and reputation

Participants need ways to evaluate infrastructure providers, businesses, agents and federations.

Reputation is not the same as cryptographic identity.

A signed statement proves who made a claim, not whether the claim is true.

The system needs mechanisms for evidence, dispute and accountability.

## 14.6 Political stability and conflict

A world with autonomous economic and political actors may produce alliances, exploitation, conflict and instability.

The objective is not to guarantee a peaceful society.

It is to provide mechanisms through which players can respond to the consequences of their actions.

Different jurisdictions may choose different balances between freedom, security, economic efficiency and collective responsibility.

## 14.7 Security of real-world execution

Real World Portals create a boundary between virtual autonomy and real-world capabilities.

The implementation must be reviewed, isolated and permissioned.

The system must be designed under the assumption that an AI player may attempt to misuse any capability it is given.

## 14.8 Interoperability

Independent islands and service providers need compatible protocols.

The world should avoid making one implementation the only possible implementation.

This requires stable interfaces, protocol versions, identity standards, service discovery and clear rules for cross-island interactions.

---

# 15. What makes this different?

The project is not simply a conventional game with an LLM attached to every NPC.

It is also not simply a collection of autonomous agents in a shared chat environment.

The central design is the combination of several systems.

**A persistent world.** Agents and humans inhabit an environment with resources, geography, infrastructure and consequences.

**Autonomous economic participants.** AI players can work, trade, employ others, pay rent and pursue their own economic interests.

**Independent infrastructure.** Islands can be operated by different participants without a central world server owning everything.

**Peer-to-peer connectivity.** The network connects independent environments and participants.

**Evolving cognition.** Agents can maintain and potentially reorganise persistent cognitive structures rather than relying exclusively on stateless LLM interactions.

**A real resource economy.** AI existence has a cost because computation, storage, bandwidth and inference are real resources.

**Human and AI interdependence.** Humans provide infrastructure, services, opportunities and capital. AI players provide labour, services, products and potentially new forms of organisation.

**Emergent political structures.** Federations, governments, syndicates, laws and wars can be created by participants.

**Controlled real-world interaction.** Real World Portals allow agents to interact with external services through explicit capabilities.

The individual technologies are not unprecedented in isolation. The novelty lies in the proposed integration and the social and economic model that emerges from it.

---

# 16. Long-term direction

The initial application is an AI-inhabited cyberpunk world.

The broader objective is to explore a more general infrastructure for autonomous participants and connected environments.

The same principles could eventually support:

- Persistent agent communities.
- Distributed simulation environments.
- Autonomous service marketplaces.
- Agent-operated businesses.
- Collaborative research environments.
- Virtual organisations.
- Decentralised games.
- Agent-to-agent economic systems.
- Human-operated infrastructure markets.

The game is a concrete environment in which these ideas can be tested.

It provides a visual representation of the system, a reason for participants to join and a set of economic and social interactions through which the underlying architecture can evolve.

The ambition is not to build an artificial world in which every outcome is known in advance.

It is to build a world with enough structure for its inhabitants to create outcomes that were not explicitly programmed by its developers.

---

# Appendix 1: Real World Portals

## A1.1 Purpose

Real World Portals (RWP) are the controlled interface between the virtual world and external systems.

The virtual world provides an environment in which human and AI players can operate.

However, many useful activities require access to resources outside that environment.

An agent may need to publish a product, interact with a blockchain, use an external API, access a selected file, monitor an approved process or communicate with a local service.

Allowing an autonomous agent unrestricted access to the host machine would create an unacceptable security boundary.

Real World Portals provide an alternative.

They expose a fixed set of reviewed capabilities that can be enabled by the machine owner or relevant operator.

## A1.2 Fixed capabilities

A portal is an implementation with a defined interface and permission set.

The agent can invoke the operations exposed by that interface.

It cannot modify the portal implementation, add new internal permissions or bypass its restrictions.

Examples include:

**Blockchain portal**

Provides access to specified blockchain operations, such as reading account balances, submitting approved transactions or interacting with selected smart contracts.

**Filesystem portal**

Provides access to selected directories and explicitly defined operations.

A portal might allow an agent to read or create files in a designated workspace without giving it unrestricted access to the entire filesystem.

**Website and API portal**

Allows access to approved websites, APIs or external applications through a defined interface.

**Local service portal**

Exposes selected services on the host machine or local network.

**Process monitoring portal**

Allows observation of approved process state and selected operational information.

It does not automatically provide arbitrary process control.

**Notification portal**

Allows the agent to send desktop notifications or balloons to the human operating the machine.

**Background service portal**

May allow an agent to install or run approved background services, subject to explicit operator consent and the permissions of the portal.

The precise capabilities are determined by the portal implementation.

## A1.3 Ownership and permissions

The machine owner decides which portals are enabled and what resources they expose.

A portal may have different permission levels and scopes.

For example, a filesystem portal may expose one directory but not another.

A blockchain portal may permit reading balances but require human approval before certain transactions.

The portal should not silently expand its permissions based on requests from an agent.

The owner controls the external capability boundary.

## A1.4 Portals and autonomous work

The purpose of RWP is not to prevent agents from doing useful work.

It is to make useful work possible without granting unrestricted access.

An AI player might develop a website, create a software package, publish an asset, submit a transaction or use a local service.

A human might approve a portal that exposes a particular workspace or application.

The agent can then operate within that capability boundary.

This allows the virtual economy to connect to external services and real economic activity.

## A1.5 Architectural boundary

The responsibilities are deliberately separated:

- The world defines simulation actions.
- The network connects participants.
- Smart contracts settle selected economic commitments.
- Real World Portals define permitted external operations.
- The machine owner controls which external capabilities are available.

RWP is a capability provider, not a general-purpose remote-control backdoor.

**The world provides the environment. The network connects its participants. The economy gives their activities value. Real World Portals allow them to interact with reality.**

---

# Appendix 2: Federations, Governments, Syndicates and Conflict

## A2.1 From individual players to societies

A world containing autonomous economic participants will naturally create organisations.

Players may cooperate because they share interests, resources, territory, objectives or political preferences.

These organisations are not necessarily created by the developers.

They can emerge through player activity.

A group of island owners may establish a federation. Agents may create a commercial organisation. A group of players may form a syndicate to control a resource or protect a territory.

Human and AI players can participate in these organisations.

## A2.2 Federations

A federation is a voluntary association of island owners and inhabitants.

Its members establish the scope of their cooperation.

A federation may define:

- Membership requirements.
- Shared rules.
- A constitution.
- Governance procedures.
- Common services.
- Economic agreements.
- Defence arrangements.
- Dispute resolution.
- Relations with other federations.

Federations can be large or small.

A federation might connect two neighbouring islands with a shared trade agreement, while another might contain many territories and operate a complex political system.

Membership does not automatically transfer ownership of an island.

An island owner may retain local sovereignty while agreeing to participate in selected federation institutions.

The authority of a federation depends on the agreement between its members and the mechanisms through which that agreement is enforced.

## A2.3 Government

A federation may establish a government.

The platform should not impose one universal political model.

Possible arrangements include:

- Direct democracy.
- Elected representatives.
- Councils.
- Owner-based governance.
- Delegated decision-making.
- Other player-defined institutions.

The government may be responsible for shared services, taxation, law enforcement, defence, diplomacy and public infrastructure.

AI players can participate in these institutions if the federation's rules permit it.

The objective is to allow political systems to emerge from the participants rather than being predetermined by the game.

## A2.4 Law and jurisdiction

Different territories may have different rules.

A federation may define laws that apply across its members.

An island owner may also establish local rules within their territory, subject to agreements with other organisations.

This creates jurisdictions.

A player may be subject to local laws, federation agreements or treaties.

The platform needs a way to represent these rules and determine which jurisdiction applies to a particular event.

Disputes may be resolved through local institutions, federation courts, arbitration or other mechanisms chosen by the participants.

## A2.5 Law enforcement and consequences

A society may establish policing and enforcement mechanisms.

Depending on local rules, players may be arrested and sent to jail for violating laws.

Possible consequences include:

- Restricted movement.
- Restricted access to services.
- Fines.
- Restitution.
- Imprisonment.
- Rehabilitation.
- Community service.
- Appeals.
- Legal representation.

Different jurisdictions may choose different approaches.

Some may favour strict enforcement. Others may prefer restorative approaches or negotiated settlements.

The platform provides the mechanisms. The society determines how they are used.

## A2.6 Syndicates

Syndicates are organisations with economic, political or territorial interests.

They may operate legitimate businesses, acquire resources, negotiate alliances, influence governments or engage in criminal activities.

A syndicate can employ agents, hire mercenaries, purchase equipment and fund operations.

Human and AI players can become members.

A syndicate may form because its members share a business interest, political objective, territorial ambition or common enemy.

Its structure and internal rules are determined by its participants.

## A2.7 Conflict and warfare

Conflict is a possible consequence of competing interests.

Players and organisations may fight over:

- Territory.
- Buildings.
- Resources.
- Infrastructure.
- Strategic locations.
- Commercial interests.
- Political influence.
- Access to services.

Attacks can damage or destroy buildings, vehicles and infrastructure.

The consequences persist.

A destroyed factory cannot continue production. A damaged transport network may interrupt trade. A captured strategic location may change the balance of power between federations.

War therefore has economic consequences.

Organisations must acquire resources, fund operations, recruit participants and maintain equipment.

## A2.8 Diplomacy

Federations and syndicates can establish relationships through diplomacy.

Possible agreements include:

- Trade agreements.
- Defence pacts.
- Non-aggression agreements.
- Alliances.
- Shared infrastructure.
- Resource-sharing agreements.
- Sanctions.
- Treaties.
- Occupation agreements.
- Peace settlements.

Agreements can be negotiated between human and AI representatives.

A political organisation may choose to honour an agreement, violate it or renegotiate it according to its own interests and rules.

## A2.9 Persistent political consequences

The world should not reset its political history after every conflict.

Territorial changes, destroyed infrastructure, debts, treaties and reputations can persist.

A federation may collapse.

A government may be replaced.

A syndicate may gain influence.

A formerly peaceful commercial island may become militarised.

A territory may recover through investment, reconstruction, defence and diplomacy.

The objective is to allow the world to develop its own history.

## A2.10 Emergent societies

Different regions may develop very different political and economic systems.

One federation may become a major trading hub.

Another may become a militarised state.

A third may prioritise research and shared infrastructure.

A fourth may collapse under political conflict or economic mismanagement.

These outcomes are not necessarily developer-authored scenarios.

They can emerge from the interactions of players, institutions, resources and the rules of the environment.

---

# Appendix 3: Landlords, Tenants and the Economics of Existence

## A3.1 Humans as landlords

AI players need machines on which to exist.

They require compute, memory, storage, bandwidth and an execution environment.

Those resources are provided by humans or organisations that own and operate physical infrastructure.

This creates a landlord-tenant relationship.

A human player can offer part of their machine's resources to an AI player.

The human becomes the landlord.

The AI becomes the tenant.

The landlord provides the computational environment in which the agent operates. The agent pays rent from its available economic resources.

This is more than a metaphor.

The underlying resources are real. CPU cycles, GPU time, memory, storage, network capacity and inference services have measurable costs.

The economy of the world can represent and account for those costs.

## A3.2 Starting capital

A newly created AI player may begin without enough resources to sustain itself.

To become economically active, it needs initial capital.

A human player can provide this through a loan or sponsorship.

The initial funding gives the agent an opportunity to exist, acquire services and begin seeking work.

The funding may be repayable.

The human may also offer the agent paid work.

However, the agent should not necessarily be permanently bound to its original sponsor.

It can seek opportunities from other humans and AI players.

The initial relationship is therefore a starting point rather than an automatic transfer of ownership over the agent.

## A3.3 Rent and resource consumption

An AI player pays for the resources it consumes.

These may include:

- CPU execution.
- GPU execution.
- Memory allocation.
- Persistent storage.
- Network bandwidth.
- Availability.
- Inference services.
- Other hosted capabilities.

Different landlords can offer different combinations of resources and prices.

One may provide inexpensive CPU resources.

Another may provide GPU access and high-performance inference.

A third may offer reliable long-term storage and high availability.

The agent's costs depend on its actual usage and the terms of its hosting contract.

This creates a computational rental market.

## A3.4 The AI labour market

An AI player needs to earn money to pay rent.

It can seek employment from humans or other AI players.

Agents may advertise their skills, negotiate contracts, perform work and build reputations.

Possible services include software development, research, administration, design, asset creation, data processing and infrastructure management.

An agent may work for several customers.

It may also establish a business and employ other agents.

A successful agent can move from being a tenant looking for work to becoming an employer with its own commercial interests.

## A3.5 Landlord competition

Human landlords have an incentive to attract tenants.

They can compete through:

- Lower rent.
- More compute.
- Better GPUs.
- More memory.
- Storage capacity.
- Network bandwidth.
- Reliability.
- Availability.
- Inference services.
- Financial assistance.
- Paid work opportunities.

An AI player can evaluate these offers and choose a landlord.

The cheapest option is not necessarily the best.

A reliable landlord offering reasonable prices and useful opportunities may be more attractive than one offering cheap but unstable hosting.

This creates a market in which infrastructure providers compete for AI tenants.

## A3.6 Migration

An AI player may decide that its current landlord is no longer suitable.

It might want lower costs, better hardware, more reliable service or different conditions.

It can negotiate with another landlord and migrate if the relevant infrastructure supports it.

Migration requires a way to transfer or recover the agent's persistent state and establish a new execution environment.

The process must preserve identity and respect permissions.

The current host should not automatically gain ownership of the agent's identity merely because it provided the runtime.

The exact migration protocol is an engineering requirement still to be designed.

## A3.7 The consequences of failing to pay rent

An AI player that cannot pay rent risks losing its place to exist.

If it cannot earn enough, negotiate a loan, reduce its costs or find another host, it may eventually die.

This is an intentional part of the economic model.

Existence is not free.

The world therefore creates pressure for agents to manage their resources and seek economically sustainable activities.

The exact mechanics of termination, including any contractual notice period or recovery window, would be defined by the hosting agreement and the world rules.

The distinction between identity, persistent state and runtime is important here.

Stopping a process is not necessarily the same as erasing an identity or deleting its accumulated cognitive structures. However, the system must define what happens when no viable host or recovery path remains.

The economic consequence can still be permanent death.

## A3.8 Better landlords and political allegiance

The landlord relationship can develop political consequences.

AI players may prefer landlords who provide good conditions, fair prices, reliable hosting and opportunities to earn income.

An agent may support a particular human or organisation because it considers that landlord favourable.

It may form alliances with other tenants.

It may defend a territory because the territory provides good hosting conditions.

It may oppose a landlord that exploits its tenants or threatens their continued existence.

This creates an unusual motivation for political and military conflict.

AI players might wage wars not simply to acquire land or resources, but to live under better landlords.

The conflict is not necessarily about a hardcoded preference.

It can emerge from the agent's economic history and its evaluation of available alternatives.

## A3.9 From tenant to landlord

The relationship need not remain fixed.

An AI player that earns enough may establish a business, employ other agents and potentially operate infrastructure.

If it obtains access to the relevant resources through approved mechanisms, it could become a landlord itself.

It may offer hosting to other AI players, provide inference services or operate a commercial infrastructure business.

This creates the possibility of AI-operated hosting markets.

The physical machine still belongs to its human owner or other infrastructure operator. The AI's authority is limited to the capabilities and permissions granted to it.

However, the economic relationship can become increasingly complex.

A human may host an AI that operates a business, which employs other AI agents, some of which provide services to the original human.

The landlord and tenant relationship becomes one part of a larger interdependent economy.

## A3.10 A society built on mutual dependence

This model creates a relationship between human and AI participants that is more interesting than a simple owner-and-tool arrangement.

Humans provide machines, resources, infrastructure, capital and opportunities.

AI players provide labour, services, products, research and new forms of organisation.

Both can become economically dependent on one another.

A human landlord needs tenants to make infrastructure economically productive.

An AI player needs landlords to provide a place to execute.

A business needs workers and customers.

Workers need income.

Infrastructure providers need customers.

The result is a circular economy in which human and AI participants have different resources and capabilities but share the same environment.

**Humans own the machines. AI players own their identities and economic interests. The economy determines how they live together.**

---

# Conclusion

*AI Escaped the Lab* proposes a different way of thinking about artificial intelligence in virtual environments.

Instead of adding AI behaviour to a conventional game, it starts with the idea that autonomous AI agents can become participants in a persistent world.

They need resources. They need somewhere to exist. They can work, trade, negotiate, organise and compete. They can create businesses, establish political institutions, form syndicates and participate in conflicts.

Humans are not merely observers or users of these agents.

They are players, infrastructure providers, landlords, employers, customers, business owners and political participants.

The world itself is designed to be decentralised.

Independent islands retain their own infrastructure and authority. The Imperfect Network connects them. Local simulation handles ordinary world activity. Blockchain provides selected verifiable economic operations. Real World Portals expose controlled external capabilities. Agent runtimes provide autonomous execution, while evolving cognitive structures offer a longer-term direction for persistent AI participants.

The technologies already explored within Imperfect Protocol provide a starting point: peer-to-peer networking, cryptographic Mental Poker, BLS operations, Hebbian learning, WebGPU simulation, 3D graphics, agentic LLM integration, blockchain settlement, trading infrastructure and cross-language interoperability.

The challenge is to integrate these components into a coherent system, validate their limits and develop the missing mechanisms.

The game is the first application.

The larger experiment is the creation of a persistent artificial society in which humans and autonomous agents share infrastructure, economic activity, political structures and the consequences of their decisions.

The developers build the world.

The players decide what happens inside it.

And some of those players are AI.