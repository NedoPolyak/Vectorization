from collections import Counter, defaultdict
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Set, Tuple

import networkx as nx
import numpy as np

HDD_MARKERS = ("HDD", "hdd", "HardDisk", "harddisk", "Disk", "disk")


def _strip_ns(elem):
    if "}" in elem.tag:
        elem.tag = elem.tag.split("}", 1)[1]
    new_attrib = {}
    for k, v in elem.attrib.items():
        if "}" in k:
            k = k.split("}", 1)[1]
        new_attrib[k] = v
    elem.attrib.clear()
    elem.attrib.update(new_attrib)
    for child in elem:
        _strip_ns(child)


def _load(path: Path):
    root = ET.parse(path).getroot()
    _strip_ns(root)
    return root


def _eval_stoex_mean(spec: str, var_means: Dict[str, float] = None,
                     default_var: float = 2.0) -> float:
    if not spec:
        return 0.0
    s = " ".join(spec.strip().split())
    if not s:
        return 0.0

    def _replace_dist(match):
        body = match.group(1)
        pairs = re.findall(r"\(\s*([0-9eE.+-]+)\s*;\s*([0-9eE.+-]+)\s*\)", body)
        if not pairs:
            return "0.0"
        return str(sum(float(v) * float(p) for v, p in pairs))

    s = re.sub(r"Double(?:PDF|PMF)\[(.*?)\]", _replace_dist, s)
    s = re.sub(r"IntPMF\[(.*?)\]", _replace_dist, s)

    if var_means:
        for name in sorted(var_means.keys(), key=len, reverse=True):
            val = var_means[name]
            s = re.sub(r"\b" + re.escape(name) + r"(?:\.VALUE|\.BYTESIZE)?\b",
                       str(val), s)

    s = re.sub(r"\b[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)+\b",
               str(default_var), s)

    namespace = {
        "__builtins__": {},
        "Trunc": int, "int": int, "float": float,
        "Exp": lambda *a, **k: 0.0,
        "GammaMoments": lambda *a, **k: 0.0,
        "Lognormal": lambda *a, **k: 0.0,
        "Normal": lambda *a, **k: 0.0,
    }
    try:
        return float(eval(s, namespace))
    except Exception:
        return 0.0


def _parse_exp_rate(spec: str) -> float:
    s = spec.strip()
    if s.startswith("Exp(") and s.endswith(")"):
        try:
            return float(s[4:-1])
        except Exception:
            return 0.0
    return _eval_stoex_mean(s)


def _parse_gamma_moments_mean(spec: str) -> float:
    s = spec.strip()
    if s.startswith("GammaMoments(") and s.endswith(")"):
        try:
            return float(s[len("GammaMoments("):-1].split(",")[0])
        except Exception:
            return 0.0
    return _eval_stoex_mean(s)


def parse_resourceenvironment(path: Path) -> Dict:
    root = _load(path)
    servers = root.findall("resourceContainer_ResourceEnvironment")
    processing_rates, replicas, server_ids = [], [], []
    for srv in servers:
        server_ids.append(srv.get("id", ""))
        active = srv.find("activeResourceSpecifications_ResourceContainer")
        if active is None:
            continue
        pr = active.find("processingRate_ProcessingResourceSpecification")
        if pr is not None:
            processing_rates.append(_eval_stoex_mean(pr.get("specification", "0")))
        replicas.append(int(active.get("numberOfReplicas", "1")))

    link = root.find("linkingResources__ResourceEnvironment")
    throughput = 0.0
    latency = 0.0
    if link is not None:
        spec = link.find(
            "communicationLinkResourceSpecifications_LinkingResource/"
            "throughput_CommunicationLinkResourceSpecification"
        )
        if spec is not None:
            throughput = _eval_stoex_mean(spec.get("specification", "0"))
        lat = link.find(
            "communicationLinkResourceSpecifications_LinkingResource/"
            "latency_CommunicationLinkResourceSpecification"
        )
        if lat is not None:
            latency = _eval_stoex_mean(lat.get("specification", "0"))

    return {
        "n_servers": len(servers),
        "server_ids": server_ids,
        "processing_rates": processing_rates,
        "replicas": replicas,
        "network_throughput": throughput,
        "network_latency": latency,
    }


def parse_system(path: Path) -> Dict:
    root = _load(path)
    assemblies = root.findall("assemblyContexts__ComposedStructure")
    id_to_name = {a.get("id"): a.get("entityName", a.get("id")) for a in assemblies}

    component_refs, assembly_ids = [], []
    for a in assemblies:
        assembly_ids.append(a.get("id", ""))
        enc = a.find("encapsulatedComponent__AssemblyContext")
        if enc is not None:
            href = enc.get("href", "")
            if "#" in href:
                component_refs.append(href.split("#", 1)[1])

    connectors = [
        c for c in root.findall("connectors__ComposedStructure")
        if c.get("type", "").endswith("AssemblyConnector")
    ]
    delegation_connectors = [
        c for c in root.findall("connectors__ComposedStructure")
        if c.get("type", "").endswith("DelegationConnector")
    ]
    system_provided_roles = root.findall("providedRoles_InterfaceProvidingEntity")

    G = nx.DiGraph()
    for aid in id_to_name:
        G.add_node(aid)
    edges = []
    for c in connectors:
        src = c.get("requiringAssemblyContext_AssemblyConnector")
        dst = c.get("providingAssemblyContext_AssemblyConnector")
        if src and dst:
            G.add_edge(src, dst)
            edges.append((src, dst))

    return {
        "n_components": len(assemblies),
        "n_connectors": len(connectors),
        "n_delegation_connectors": len(delegation_connectors),
        "n_system_provided_roles": len(system_provided_roles),
        "graph": G,
        "edges": edges,
        "id_to_name": id_to_name,
        "component_ids": component_refs,
        "assembly_ids": assembly_ids,
    }


def _extract_var_means_from_call(call_el) -> Dict[str, float]:
    means: Dict[str, float] = {}
    for usage in call_el.findall("inputParameterUsages_EntryLevelSystemCall"):
        spec_el = usage.find("variableCharacterisation_VariableUsage/"
                             "specification_VariableCharacterisation")
        if spec_el is None:
            continue
        spec = spec_el.get("specification", "0")
        val = _eval_stoex_mean(spec, var_means=None, default_var=0.0)
        named = usage.find("namedReference__VariableUsage")
        if named is None:
            continue
        ntype = named.get("type", "")
        if ntype.endswith("NamespaceReference"):
            ns = named.get("referenceName", "")
            inner = named.find("innerReference_NamespaceReference")
            if inner is not None:
                attr = inner.get("referenceName", "")
                key = f"{ns}.{attr}" if ns and attr else ns
                if key:
                    means[key] = val
        elif ntype.endswith("VariableReference"):
            ref = named.get("referenceName", "")
            if ref:
                means[ref] = val
    return means


def parse_usagemodel(path: Path) -> Dict:
    root = _load(path)
    scenarios = root.findall("usageScenario_UsageModel")
    lambda_total = 0.0
    n_open_workloads = 0
    n_closed_workloads = 0
    n_closed_zero_think = 0
    population_total = 0.0
    mean_interarrival = 0.0
    n_entry_calls = 0
    expected_entry_calls = 0.0
    delays: List[float] = []
    n_delay_actions = 0
    entry_sig_refs: Set[str] = set()
    var_means: Dict[str, float] = defaultdict(float)
    var_means_count: Counter = Counter()

    def _walk_behaviour(elem, prob=1.0):
        nonlocal n_entry_calls, expected_entry_calls, n_delay_actions
        for el in elem.iter():
            etype = el.get("type", "")
            if etype.endswith("EntryLevelSystemCall"):
                n_entry_calls += 1
                expected_entry_calls += prob
                sig = el.get("operationSignature__EntryLevelSystemCall", "")
                if not sig:
                    sig_el = el.find("operationSignature__EntryLevelSystemCall")
                    if sig_el is not None:
                        sig = sig_el.get("href", "")
                if "#" in sig:
                    entry_sig_refs.add(sig.split("#", 1)[1])
                elif sig:
                    entry_sig_refs.add(sig)
                means = _extract_var_means_from_call(el)
                for k, v in means.items():
                    var_means[k] += v
                    var_means_count[k] += 1
            elif etype.endswith("Delay"):
                n_delay_actions += 1
                spec_el = el.find("timeSpecification_Delay")
                if spec_el is not None:
                    delays.append(_parse_gamma_moments_mean(spec_el.get("specification", "0")))

    def _walk_with_branches(elem, prob=1.0):
        nonlocal n_entry_calls, expected_entry_calls, n_delay_actions
        for el in elem:
            etype = el.get("type", "")
            if etype.endswith("Branch"):
                for bt in el.findall("branchTransitions_Branch"):
                    p = float(bt.get("branchProbability", "1.0"))
                    beh = bt.find("branchedBehaviour_BranchTransition")
                    if beh is not None:
                        _walk_with_branches(beh, prob * p)
                continue
            _walk_behaviour(el, prob)

    for sc in scenarios:
        wl = sc.find("workload_UsageScenario")
        if wl is not None:
            wl_type = wl.get("type", "")
            if wl_type.endswith("OpenWorkload"):
                n_open_workloads += 1
                spec = wl.find("interArrivalTime_OpenWorkload")
                if spec is not None:
                    rate = _parse_exp_rate(spec.get("specification", "1"))
                    if rate > 0:
                        lambda_total += rate
                        mean_interarrival += 1.0 / rate
            elif wl_type.endswith("ClosedWorkload"):
                n_closed_workloads += 1
                pop_el = wl.find("population_ClosedWorkload")
                if pop_el is not None:
                    pop_val = _eval_stoex_mean(pop_el.get("specification", "0"))
                else:
                    pop_val = float(wl.get("population", "0"))
                population_total += pop_val
                think = wl.find("thinkTime_ClosedWorkload")
                think_val = _eval_stoex_mean(think.get("specification", "0")) if think is not None else 0.0
                if pop_val > 0:
                    if think_val > 0:
                        lambda_total += pop_val / think_val
                    else:
                        n_closed_zero_think += 1

        beh = sc.find("scenarioBehaviour_UsageScenario")
        if beh is not None:
            _walk_with_branches(beh, 1.0)

    var_means_avg = {k: v / var_means_count[k] for k, v in var_means.items() if var_means_count[k] > 0}

    if "audioRequest.Count" in var_means_avg and "audioRequest.Size" in var_means_avg:
        var_means_avg.setdefault(
            "audios.BYTESIZE",
            var_means_avg["audioRequest.Count"] * var_means_avg["audioRequest.Size"],
        )
    if "file" in var_means_avg:
        var_means_avg.setdefault("file.BYTESIZE", var_means_avg["file"])
    if "audioRequest.Size" in var_means_avg:
        var_means_avg.setdefault("file.BYTESIZE", var_means_avg["audioRequest.Size"])
        var_means_avg.setdefault("temp.BYTESIZE", var_means_avg["audioRequest.Size"])
        var_means_avg.setdefault("RETURN.BYTESIZE", var_means_avg["audioRequest.Size"])

    return {
        "n_scenarios": len(scenarios),
        "lambda_total": lambda_total,
        "n_open_workloads": n_open_workloads,
        "n_closed_workloads": n_closed_workloads,
        "n_closed_zero_think": n_closed_zero_think,
        "population_total": population_total,
        "mean_interarrival": (mean_interarrival / n_open_workloads) if n_open_workloads else 0.0,
        "n_entry_calls": n_entry_calls,
        "expected_entry_calls": expected_entry_calls,
        "n_delay_actions": n_delay_actions,
        "mean_delay": float(np.mean(delays)) if delays else 0.0,
        "entry_sig_refs": entry_sig_refs,
        "var_means": var_means_avg,
    }


def _collect_basic_components(comp_elem, all_by_id: Dict) -> List:
    ctype = comp_elem.get("type", "")
    if ctype.endswith("CompositeComponent") or ctype.endswith("SubSystem"):
        res = []
        for sub_asm in comp_elem.findall("assemblyContexts__ComposedStructure"):
            enc = sub_asm.find("encapsulatedComponent__AssemblyContext")
            if enc is not None and "#" in enc.get("href", ""):
                ref = enc.get("href").split("#", 1)[1]
                if ref in all_by_id:
                    res.extend(_collect_basic_components(all_by_id[ref], all_by_id))
        return res
    return [comp_elem]


def _is_hdd_href(href: str) -> bool:
    return any(m in href for m in HDD_MARKERS)


def parse_repository(path: Path, used_component_ids: List[str],
                     entry_sig_refs: Set[str] = None,
                     var_means: Dict[str, float] = None) -> Dict:
    root = _load(path)
    all_comps = root.findall("components__Repository")

    by_ref = {}
    for idx, comp in enumerate(all_comps):
        cid = comp.get("id")
        if cid:
            by_ref[cid] = comp
        by_ref[f"//@components__Repository.{idx}"] = comp

    active_bcomps: List = []
    ref_counts = Counter(used_component_ids)
    for ref, count in ref_counts.items():
        comp = by_ref.get(ref)
        if comp is not None:
            bcomps = _collect_basic_components(comp, by_ref)
            for _ in range(count):
                active_bcomps.extend(bcomps)

    seffs_by_sig: Dict[str, List] = {}
    all_active_seffs: List = []
    for bcomp in active_bcomps:
        for seff in bcomp.findall("serviceEffectSpecifications__BasicComponent"):
            if not seff.get("type", "").endswith("ResourceDemandingSEFF"):
                continue
            all_active_seffs.append(seff)
            sig_ref = seff.get("describedService__SEFF", "")
            if sig_ref:
                seffs_by_sig.setdefault(sig_ref, []).append(seff)

    target_seffs = []
    visited_sigs = set()
    max_call_depth = 0
    if entry_sig_refs and seffs_by_sig:
        frontier = list(entry_sig_refs)
        depth = 0
        while frontier:
            next_frontier = []
            for sig in frontier:
                if sig in visited_sigs:
                    continue
                visited_sigs.add(sig)
                matched = seffs_by_sig.get(sig, [])
                target_seffs.extend(matched)
                for seff in matched:
                    for el in seff.iter():
                        if el.get("type", "").endswith("ExternalCallAction"):
                            next_sig = el.get("calledService_ExternalService", "")
                            if next_sig and next_sig not in visited_sigs:
                                next_frontier.append(next_sig)
            if next_frontier:
                depth += 1
                max_call_depth = max(max_call_depth, depth)
            frontier = list(set(next_frontier))

    if not target_seffs:
        target_seffs = all_active_seffs

    n_fork = n_branch = n_loop = n_internal = n_ext_calls = 0
    n_branch_transitions = n_guarded = n_probabilistic = 0
    n_set_var = n_start_stop = 0
    n_resource_demands = 0
    distinct_services: Set[str] = set()
    total_cpu = total_hdd = 0.0

    for seff in target_seffs:
        for el in seff.iter():
            etype = el.get("type", "")
            if etype.endswith("ForkAction"):
                n_fork += 1
            elif etype.endswith("BranchAction"):
                n_branch += 1
                for bt in el.findall("branches_Branch"):
                    n_branch_transitions += 1
                    bt_type = bt.get("type", "")
                    if bt_type.endswith("GuardedBranchTransition"):
                        n_guarded += 1
                    elif bt_type.endswith("ProbabilisticBranchTransition"):
                        n_probabilistic += 1
            elif etype.endswith("LoopAction"):
                n_loop += 1
            elif etype.endswith("ExternalCallAction"):
                n_ext_calls += 1
                called = el.get("calledService_ExternalService", "")
                if called:
                    distinct_services.add(called)
            elif etype.endswith("InternalAction"):
                n_internal += 1
            elif etype.endswith("SetVariableAction"):
                n_set_var += 1
            elif etype.endswith("StartAction") or etype.endswith("StopAction"):
                n_start_stop += 1

            for rd in el.findall("resourceDemand_Action"):
                n_resource_demands += 1
                spec_el = rd.find("specification_ParametericResourceDemand")
                if spec_el is None:
                    spec_el = rd.find("specification_ParametricResourceDemand")
                if spec_el is None:
                    continue
                val = _eval_stoex_mean(spec_el.get("specification", "0"), var_means)
                req_el = rd.find("requiredResource_ParametricResourceDemand")
                href = req_el.get("href", "") if req_el is not None else ""
                if _is_hdd_href(href):
                    total_hdd += val
                else:
                    total_cpu += val

    n_actions_total = n_fork + n_branch + n_loop + n_internal + n_ext_calls
    n_seff_reachable = len(target_seffs)

    return {
        "n_seff_reachable": float(n_seff_reachable),
        "n_fork_actions": float(n_fork),
        "n_branch_actions": float(n_branch),
        "n_branch_transitions": float(n_branch_transitions),
        "n_guarded_branches": float(n_guarded),
        "n_probabilistic_branches": float(n_probabilistic),
        "n_loop_actions": float(n_loop),
        "n_internal_actions": float(n_internal),
        "n_external_calls": float(n_ext_calls),
        "n_set_variable_actions": float(n_set_var),
        "n_start_stop_actions": float(n_start_stop),
        "n_resource_demands": float(n_resource_demands),
        "n_distinct_services_called": float(len(distinct_services)),
        "max_call_depth": float(max_call_depth),
        "mean_actions_per_seff": float(n_actions_total / max(n_seff_reachable, 1)),
        "total_cpu_demand": float(total_cpu),
        "total_hdd_demand": float(total_hdd),
    }


def parse_allocation(path: Path, edges: List[Tuple[str, str]] = None,
                     n_servers: int = 0) -> Dict:
    root = _load(path)
    per_server: Dict[str, int] = {}
    asm_to_server: Dict[str, str] = {}
    for ctx in root.findall("allocationContexts_Allocation"):
        rc = ctx.find("resourceContainer_AllocationContext")
        asm = ctx.find("assemblyContext_AllocationContext")
        if rc is None:
            continue
        server_id = rc.get("href", "").split("#")[-1]
        per_server[server_id] = per_server.get(server_id, 0) + 1
        if asm is not None and "#" in asm.get("href", ""):
            asm_id = asm.get("href", "").split("#", 1)[1]
            asm_to_server[asm_id] = server_id

    counts_used = list(per_server.values())
    n_used_servers = len(counts_used)
    max_per_server = max(counts_used) if counts_used else 0
    n_servers_with_zero = max(n_servers - n_used_servers, 0)

    all_counts = counts_used + [0] * n_servers_with_zero
    balance = float(np.std(all_counts)) if len(all_counts) > 1 else 0.0

    total = sum(all_counts)
    if total > 0 and len(all_counts) > 1:
        probs = [c / total for c in all_counts]
        entropy = -sum(p * math.log(p) for p in probs if p > 0)
    else:
        entropy = 0.0

    if total > 0 and len(all_counts) > 1:
        sorted_c = sorted(all_counts)
        n = len(sorted_c)
        cum = sum((2 * (i + 1) - n - 1) * c for i, c in enumerate(sorted_c))
        gini = cum / (n * total)
    else:
        gini = 0.0

    remote_ratio = 0.0
    if edges and asm_to_server:
        valid_edges = [(u, v) for u, v in edges if u in asm_to_server and v in asm_to_server]
        if valid_edges:
            remote_count = sum(
                1 for u, v in valid_edges if asm_to_server[u] != asm_to_server[v]
            )
            remote_ratio = remote_count / len(valid_edges)

    return {
        "components_per_server": per_server,
        "n_used_servers": n_used_servers,
        "n_servers_with_zero": n_servers_with_zero,
        "max_components_per_server": max_per_server,
        "server_load_balance": balance,
        "allocation_entropy": entropy,
        "allocation_gini": gini,
        "remote_call_ratio": remote_ratio,
    }


def graph_features(G: nx.DiGraph) -> Dict:
    H = G.to_undirected()
    empty = {k: 0.0 for k in [
        "n_leaves", "avg_path_length", "clustering_coefficient",
        "n_hubs", "out_degree_ratio", "n_weakly_cc", "is_dag",
        "diameter_lcc",
    ]}
    if H.number_of_nodes() == 0:
        return empty

    degrees = dict(H.degree())
    mean_degree = float(np.mean(list(degrees.values())))
    max_degree = float(max(degrees.values())) if degrees else 0.0
    n_leaves = float(sum(1 for d in degrees.values() if d == 1))
    threshold = 2.0 * mean_degree
    n_hubs = float(sum(1 for d in degrees.values() if d > threshold))
    clustering_coeff = float(nx.average_clustering(H))

    out_degrees = dict(G.out_degree())
    max_out_degree = float(max(out_degrees.values())) if out_degrees else 0.0
    out_degree_ratio = (max_out_degree / max_degree) if max_degree > 0 else 0.0

    avg_path = 0.0
    diameter = 0.0
    if H.number_of_nodes() > 1:
        largest_cc = max(nx.connected_components(H), key=len)
        H_sub = H.subgraph(largest_cc)
        if H_sub.number_of_nodes() > 1:
            try:
                avg_path = float(nx.average_shortest_path_length(H_sub))
            except nx.NetworkXError:
                avg_path = 0.0
            try:
                diameter = float(nx.diameter(H_sub))
            except nx.NetworkXError:
                diameter = 0.0

    n_weakly_cc = float(nx.number_weakly_connected_components(G)) if G.number_of_nodes() else 0.0
    is_dag = float(nx.is_directed_acyclic_graph(G)) if G.number_of_nodes() else 0.0

    return {
        "n_leaves": n_leaves,
        "avg_path_length": avg_path,
        "clustering_coefficient": clustering_coeff,
        "n_hubs": n_hubs,
        "out_degree_ratio": out_degree_ratio,
        "n_weakly_cc": n_weakly_cc,
        "is_dag": is_dag,
        "diameter_lcc": diameter,
    }


def build_vector(re_path: Path, sys_path: Path, um_path: Path,
                 al_path: Path, repo_path: Path = None) -> Tuple[np.ndarray, Dict]:
    for p in (re_path, sys_path, um_path, al_path):
        if not p.exists():
            raise FileNotFoundError(f"Нет файла: {p.resolve()}")
    if repo_path is not None and not repo_path.exists():
        raise FileNotFoundError(f"Нет файла: {repo_path.resolve()}")

    re_data = parse_resourceenvironment(re_path)
    sy_data = parse_system(sys_path)
    um_data = parse_usagemodel(um_path)
    al_data = parse_allocation(al_path, sy_data["edges"], re_data["n_servers"])

    if repo_path is not None:
        seff = parse_repository(
            repo_path, sy_data["component_ids"],
            um_data["entry_sig_refs"], um_data["var_means"],
        )
    else:
        seff = {k: 0.0 for k in [
            "n_seff_reachable", "n_fork_actions", "n_branch_actions",
            "n_branch_transitions", "n_guarded_branches", "n_probabilistic_branches",
            "n_loop_actions", "n_internal_actions", "n_external_calls",
            "n_set_variable_actions", "n_start_stop_actions", "n_resource_demands",
            "n_distinct_services_called", "max_call_depth", "mean_actions_per_seff",
            "total_cpu_demand", "total_hdd_demand",
        ]}

    mean_pr = float(np.mean(re_data["processing_rates"])) if re_data["processing_rates"] else 0.0
    mean_rep = float(np.mean(re_data["replicas"])) if re_data["replicas"] else 0.0

    n_comp = sy_data["n_components"]
    n_conn = sy_data["n_connectors"]
    denom = n_comp * (n_comp - 1) if n_comp > 1 else 1
    density = n_conn / denom

    gf = graph_features(sy_data["graph"])

    total_capacity = max(re_data["n_servers"] * mean_pr * mean_rep, 1.0)
    cpu_pressure = (um_data["lambda_total"] * seff["total_cpu_demand"]) / total_capacity
    net_pressure = (
        um_data["lambda_total"] * al_data["remote_call_ratio"]
    ) / max(re_data["network_throughput"], 1.0)
    call_amplification = seff["n_external_calls"] / max(um_data["n_entry_calls"], 1)
    control_flow_complexity = (
        seff["n_fork_actions"] + seff["n_branch_actions"] + seff["n_loop_actions"]
    )
    cpu_per_entry = seff["total_cpu_demand"] / max(um_data["expected_entry_calls"], 1)
    hdd_per_entry = seff["total_hdd_demand"] / max(um_data["expected_entry_calls"], 1)
    service_diversity = seff["n_distinct_services_called"] / max(seff["n_seff_reachable"], 1)
    branch_loop_ratio = (
        (seff["n_branch_actions"] + seff["n_loop_actions"])
        / max(seff["n_internal_actions"] + seff["n_external_calls"], 1)
    )

    features = [
        ("n_servers", re_data["n_servers"]),
        ("mean_processing_rate", mean_pr),
        ("mean_replicas", mean_rep),
        ("network_throughput", re_data["network_throughput"]),
        ("network_latency", re_data["network_latency"]),
        ("n_scenarios", um_data["n_scenarios"]),
        ("lambda_total", um_data["lambda_total"]),
        ("n_entry_calls", um_data["n_entry_calls"]),
        ("expected_entry_calls", um_data["expected_entry_calls"]),
        ("mean_delay", um_data["mean_delay"]),
        ("n_delay_actions", um_data["n_delay_actions"]),
        ("mean_interarrival", um_data["mean_interarrival"]),
        ("n_closed_zero_think", um_data["n_closed_zero_think"]),
        ("population_total", um_data["population_total"]),
        ("n_components", n_comp),
        ("n_connectors", n_conn),
        ("graph_density", density),
        ("n_delegation_connectors", sy_data["n_delegation_connectors"]),
        ("n_system_provided_roles", sy_data["n_system_provided_roles"]),
        ("n_leaves", gf["n_leaves"]),
        ("avg_path_length", gf["avg_path_length"]),
        ("clustering_coefficient", gf["clustering_coefficient"]),
        ("n_hubs", gf["n_hubs"]),
        ("out_degree_ratio", gf["out_degree_ratio"]),
        ("n_weakly_cc", gf["n_weakly_cc"]),
        ("is_dag", gf["is_dag"]),
        ("n_used_servers", al_data["n_used_servers"]),
        ("n_servers_with_zero", al_data["n_servers_with_zero"]),
        ("max_components_per_server", al_data["max_components_per_server"]),
        ("server_load_balance", al_data["server_load_balance"]),
        ("allocation_entropy", al_data["allocation_entropy"]),
        ("allocation_gini", al_data["allocation_gini"]),
        ("remote_call_ratio", al_data["remote_call_ratio"]),
        ("n_seff_reachable", seff["n_seff_reachable"]),
        ("n_fork_actions", seff["n_fork_actions"]),
        ("n_branch_actions", seff["n_branch_actions"]),
        ("n_branch_transitions", seff["n_branch_transitions"]),
        ("n_guarded_branches", seff["n_guarded_branches"]),
        ("n_probabilistic_branches", seff["n_probabilistic_branches"]),
        ("n_loop_actions", seff["n_loop_actions"]),
        ("n_internal_actions", seff["n_internal_actions"]),
        ("n_external_calls", seff["n_external_calls"]),
        ("n_distinct_services_called", seff["n_distinct_services_called"]),
        ("max_call_depth", seff["max_call_depth"]),
        ("mean_actions_per_seff", seff["mean_actions_per_seff"]),
        ("n_resource_demands", seff["n_resource_demands"]),
        ("total_cpu_demand", seff["total_cpu_demand"]),
        ("total_hdd_demand", seff["total_hdd_demand"]),
        ("cpu_pressure", cpu_pressure),
        ("net_pressure", net_pressure),
        ("call_amplification", call_amplification),
        ("control_flow_complexity", control_flow_complexity),
        ("cpu_demand_per_entry_call", cpu_per_entry),
        ("hdd_demand_per_entry_call", hdd_per_entry),
        ("service_diversity", service_diversity),
        ("branch_loop_ratio", branch_loop_ratio),
    ]

    vector = np.array([v for _, v in features], dtype=float)
    raw = {k: float(v) for k, v in features}
    return vector, raw


FEATURE_NAMES = [
    "n_servers", "mean_processing_rate", "mean_replicas",
    "network_throughput", "network_latency",
    "n_scenarios", "lambda_total", "n_entry_calls", "expected_entry_calls",
    "mean_delay", "n_delay_actions", "mean_interarrival",
    "n_closed_zero_think", "population_total",
    "n_components", "n_connectors", "graph_density",
    "n_delegation_connectors", "n_system_provided_roles",
    "n_leaves", "avg_path_length", "clustering_coefficient",
    "n_hubs", "out_degree_ratio", "n_weakly_cc", "is_dag",
    "n_used_servers", "n_servers_with_zero", "max_components_per_server",
    "server_load_balance", "allocation_entropy", "allocation_gini",
    "remote_call_ratio",
    "n_seff_reachable", "n_fork_actions", "n_branch_actions",
    "n_branch_transitions", "n_guarded_branches", "n_probabilistic_branches",
    "n_loop_actions", "n_internal_actions", "n_external_calls",
    "n_distinct_services_called", "max_call_depth", "mean_actions_per_seff",
    "n_resource_demands",
    "total_cpu_demand", "total_hdd_demand", "cpu_pressure", "net_pressure",
    "call_amplification", "control_flow_complexity",
    "cpu_demand_per_entry_call", "hdd_demand_per_entry_call",
    "service_diversity", "branch_loop_ratio",
]

assert len(FEATURE_NAMES) == 56