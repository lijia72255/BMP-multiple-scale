from nsga2_core import evolve
import os
import numpy as np
import pandas as pd
import random
from scipy.interpolate import make_interp_spline, interp1d, UnivariateSpline
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# Basic information
Path = os.path.dirname(os.path.abspath(__file__))
targetwatershed = "Liaohe_tradition"

# ==========================================
# 1. WatershedModel class 
# ==========================================
class WatershedModel:
    def __init__(self, watershed_name, root_path):
        self.watershed_name = watershed_name
        self.path = root_path
        self.file_path = os.path.join(self.path, self.watershed_name + ".xlsx")
        
        self._excel2np = lambda sheet: self._read_excel_to_np(sheet)

        # Load base matrices
        self.H = self._excel2np("H")[:, 1:]
        self.rawE = self._excel2np("E")[:, 1:]
        self.rawR = self._excel2np("R")[:, 1:]
        self.nws = self.H.shape[0] 

        # Initialize storage
        self.ENG_EFFICIENCIES = {} 
        self.ENG_COSTS = {}       
        self.MGT_EFFICIENCIES = {} 
        self.MGT_COSTS = {}        
        self.BMP_CAPACITIES = {} 

        self.BMP_TYPES_ENG = []
        self.BMP_TYPES_MGT = []

        # Load data
        self._load_engineering_bmps() 
        self._load_management_bmps()  
        self._load_bmp_capacities()   
        
        self.ALL_BMP_TYPES = self.BMP_TYPES_ENG + self.BMP_TYPES_MGT
        
        # Build mutually exclusive groups
        self.groups = self._build_mutual_exclusive_groups()

    def _read_excel_to_np(self, sheet_name):
        try:
            df = pd.read_excel(self.file_path, sheet_name=sheet_name, engine='openpyxl')
            npArray = df.to_numpy()
            mask = np.isin(npArray, pd.unique(df.select_dtypes('object').values.ravel()), invert=True)
            npArray[~mask] = 0
            return npArray.astype(float)
        except Exception as e:
            print(f"Warning: Read sheet '{sheet_name}' failed: {e}")
            return np.array([])

    def _load_bmp_capacities(self):
        try:
            df = pd.read_excel(self.file_path, sheet_name="BMP-Y", engine='openpyxl')
            self.BMP_CAPACITIES = {row.iloc[0]: row.iloc[1] for _, row in df.iterrows()}
        except Exception as e:
            raise

    def get_bmp_capacity(self, bmp_type):
        return self.BMP_CAPACITIES.get(bmp_type, float('inf'))

    def _load_engineering_bmps(self):
        try:
            df = pd.read_excel(self.file_path, sheet_name="BMP", engine='openpyxl')
            self.BMP_TYPES_ENG = df.columns[1:].tolist()
            df_eff = df.iloc[:-1, :]
            for idx, bmp in enumerate(self.BMP_TYPES_ENG):
                self.ENG_EFFICIENCIES[bmp] = df_eff.iloc[:, idx + 1].values
            for idx, bmp in enumerate(self.BMP_TYPES_ENG):
                self.ENG_COSTS[bmp] = float(df.iloc[-1, idx + 1])
                if not np.isfinite(self.ENG_COSTS[bmp]):
                    raise ValueError(f"Invalid engineering cost for {bmp}")
        except Exception as e:
            raise ValueError("Cannot load engineering BMPs") from e

    def get_engineering_reduction(self, watershed_idx, bmp_type):
        return self.ENG_EFFICIENCIES[bmp_type][watershed_idx]

    def get_engineering_cost(self, bmp_type):
        return self.ENG_COSTS[bmp_type]

    def _load_management_bmps(self):
        try:
            df_m = pd.read_excel(self.file_path, sheet_name="BMP-M", engine='openpyxl')
            self.BMP_TYPES_MGT = df_m.columns[1:].tolist()
            for idx, bmp in enumerate(self.BMP_TYPES_MGT):
                self.MGT_EFFICIENCIES[bmp] = df_m.iloc[:, idx + 1].values
            
            df_mc = pd.read_excel(self.file_path, sheet_name="BMP-MC", engine='openpyxl')
            for idx, bmp in enumerate(self.BMP_TYPES_MGT):
                val = df_mc.iloc[0, idx + 1] if not df_mc.empty else 0
                self.MGT_COSTS[bmp] = val
        except Exception as e:
            raise

    def get_management_reduction(self, watershed_idx, bmp_type):
        return self.MGT_EFFICIENCIES[bmp_type][watershed_idx]

    def get_management_cost(self, bmp_type):
        return self.MGT_COSTS.get(bmp_type, 0)

    # Strictly filter engineering BMPs
    def _build_mutual_exclusive_groups(self):
        groups = {}
        target_eng_prefixes = ['VFS', 'WL', 'PN', 'GW', 'NM']
        
        for bmp in self.ALL_BMP_TYPES:
            # Engineering BMPs (strict filtering)
            if bmp in self.BMP_TYPES_ENG:
                matched_prefix = None
                for prefix in target_eng_prefixes:
                    if bmp.startswith(prefix):
                        matched_prefix = prefix
                        break
                if matched_prefix:
                    if matched_prefix not in groups: groups[matched_prefix] = []
                    groups[matched_prefix].append(bmp)
            
            # Management BMPs (automatic grouping)
            elif bmp in self.BMP_TYPES_MGT:
                prefix = ""
                if '_' in bmp: prefix = bmp.split('_')[0]
                elif '-' in bmp: prefix = bmp.split('-')[0]
                else:
                    import re
                    match = re.match(r"([a-zA-Z]+)", bmp)
                    if match: prefix = match.group(1)
                    else: prefix = bmp
                
                if prefix:
                    if prefix not in groups: groups[prefix] = []
                    groups[prefix].append(bmp)
        return groups


# ==========================================
# 2. OBJ class 
# (Distinguish reduction scopes in translation)
# ==========================================
class OBJ():
    def __init__(self, model):
        self.model = model
        self.H = model.H
        self.nws = model.nws
        self.eps = 29
        self.BMP_TYPES = model.ALL_BMP_TYPES 
        
        E_base = model.rawE[:, :2].T
        z_base = self.HnVE(self.H, model.rawR[:, 0], E_base, self.nws, self.eps)
        self.baseline_total_contribution = np.sum(z_base)

    def calculate_adjusted_efficiency(self, watershed_idx, bmp_type, raw_efficiency, temp_E):
        """Calculate reduction efficiency subject to capacity limits"""
        capacity = self.model.get_bmp_capacity(bmp_type)
        if capacity == float('inf'):
            return raw_efficiency

        z = self.HnVE(self.model.H, self.model.rawR[:, 0], temp_E, self.nws, watershed_idx)
        inflow_load = np.sum(z[:, 0])
        
        potential_reduction = inflow_load * raw_efficiency
        
        if potential_reduction >= capacity:
            if inflow_load > 1e-9:
                return capacity / inflow_load
            else:
                return 0.0
        else:
            return raw_efficiency

    def translation(self, x):
        nws = self.nws
        E = self.model.rawE[:, :2].T
        temp_E = np.copy(E)
        total_cost = 0
        bmp_implementation = {i: [] for i in range(nws)}

        def find_all_upstream(watershed_idx):
            all_upstream = set()
            for row_idx in range(nws):
                if self.H[row_idx, watershed_idx] == 1:
                    all_upstream.add(row_idx)
                    all_upstream.update(find_all_upstream(row_idx))
            return all_upstream

        all_upstream_subwatersheds = {}
        for watershed_idx in range(nws):
            upstream = find_all_upstream(watershed_idx)
            if upstream:
                all_upstream_subwatersheds[watershed_idx] = upstream

        for i in range(nws):
            selected_bmp_classes = set()
            
            if random.random() > 0.5: 
                for group_name, bmp_list in self.model.groups.items():
                    possible_bmps = []
                    for bmp in bmp_list:
                        if bmp in self.BMP_TYPES:
                            idx = self.BMP_TYPES.index(bmp)
                            if x[i, idx] == 1:
                                possible_bmps.append(bmp)

                    if possible_bmps and random.random() > 0.5:
                        selected_bmp = random.choice(possible_bmps)
                        
                        if group_name in selected_bmp_classes:
                             pass 
                        selected_bmp_classes.add(group_name)

                        # 1. Get original efficiencies and costs
                        raw_efficiency = 0
                        cost = 0
                        is_engineering = False # Indicate engineering BMP status

                        if selected_bmp in self.model.BMP_TYPES_ENG:
                            raw_efficiency = self.model.get_engineering_reduction(i, selected_bmp)
                            cost = self.model.get_engineering_cost(selected_bmp)
                            is_engineering = True # Engineering BMP
                        elif selected_bmp in self.model.BMP_TYPES_MGT:
                            raw_efficiency = self.model.get_management_reduction(i, selected_bmp)
                            cost = self.model.get_management_cost(selected_bmp)
                            is_engineering = False # Management BMP

                        # 2. Calculate adjusted efficiency using BMP-Y capacity limits
                        real_efficiency = self.calculate_adjusted_efficiency(i, selected_bmp, raw_efficiency, temp_E)

                        # 3. Apply reductions
                        
                        # (A) Reduce local loads (all BMPs)
                        temp_E[:, i] *= (1 - real_efficiency)
                        
                        # (B) Reduce upstream loads (engineering BMPs only)
                        if is_engineering:
                            if i in all_upstream_subwatersheds:
                                for upstream_idx in all_upstream_subwatersheds[i]:
                                    temp_E[:, upstream_idx] *= (1 - real_efficiency)
                        
                        total_cost += cost
                        bmp_implementation[i].append(selected_bmp)
                        
        return temp_E, total_cost, bmp_implementation

    def HnVE(self, H, R, E, n, k):
        y = np.dot(H, (np.eye(n, dtype=int) - np.diag(R)))
        for i in range(n):
            y[k, i] = 0
        y[k, k] = 1
        v = np.zeros([n, 1])
        v[k] = 1
        z = y
        for i in range(n - 1):
            z = np.dot(z, y)
        z = np.dot(z, v)
        z = np.dot(np.diag(z.reshape(1, -1)[0]), E.T)
        return z

    def obj(self, pop):
        H = self.H
        nws = self.nws
        eps = self.eps
        contributions = np.zeros([np.size(pop, 0), nws])
        bmp_implementation = [{} for _ in range(np.size(pop, 0))]
        total_costs = np.zeros(np.size(pop, 0))

        for i in range(np.size(pop, 0)):
            E, total_cost, bmp_implementation[i] = self.translation(pop[i])
            z = self.HnVE(H, self.model.rawR[:, 0], E, nws, eps)
            contributions[i, :] = z[:nws, 0]
            total_costs[i] = total_cost
        total_contributions = np.sum(contributions, axis=1)
        return total_contributions, total_costs,  contributions, bmp_implementation


# ==========================================
# 3. NSGA-II and main program (Unchanged)
# ==========================================
class NSGA2:
    def __init__(self, obj, pop_size=100, n_gen=500, crossover_rate=0.9, mutation_rate=0.1):
        self.obj = obj 
        self.pop_size = pop_size 
        self.n_gen = n_gen 
        self.crossover_rate = crossover_rate 
        self.mutation_rate = mutation_rate 
        self.num_genes = len(obj.BMP_TYPES)
        self.nws = obj.nws

    def initialize_population(self):
        return np.random.randint(2, size=(self.pop_size, self.nws, self.num_genes))

    def evaluate_population(self, pop):
        total_contributions, total_costs, contributions, bmp_implementation = self.obj.obj(pop)
        return total_contributions, total_costs, bmp_implementation, contributions

    def non_dominated_sort(self, pop, total_costs, total_contributions):
        n = len(pop)
        fronts = []
        domination_count = np.zeros(n)
        dominated_solutions = [[] for _ in range(n)]
        rank = np.zeros(n)
        
        constraint_threshold = 513883.9717
        feasible = total_contributions < constraint_threshold

        for i in range(n):
            for j in range(n):
                if i != j:
                    if feasible[i] and not feasible[j]:
                        dominated_solutions[i].append(j)
                    elif feasible[j] and not feasible[i]:
                        domination_count[i] += 1
                    elif feasible[i] == feasible[j]:
                        if (total_costs[i] <= total_costs[j] and total_contributions[i] <= total_contributions[j]) and \
                           (total_costs[i] < total_costs[j] or total_contributions[i] < total_contributions[j]):
                            dominated_solutions[i].append(j)
                        elif (total_costs[j] <= total_costs[i] and total_contributions[j] <= total_contributions[i]) and \
                             (total_costs[j] < total_costs[i] or total_contributions[j] < total_contributions[i]):
                            domination_count[i] += 1

        front = 0
        current_front = [i for i in range(n) if domination_count[i] == 0]

        while current_front:
            fronts.append(current_front)
            next_front = []
            for u in current_front:
                rank[u] = front
                for v in dominated_solutions[u]:
                    domination_count[v] -= 1
                    if domination_count[v] == 0:
                        next_front.append(v)
            front += 1
            current_front = next_front

        return fronts, rank

    def crossover(self, parent1, parent2):
        if np.random.rand() < self.crossover_rate:
            point = np.random.randint(1, self.nws * self.num_genes)
            child1 = np.concatenate((parent1.flatten()[:point], parent2.flatten()[point:])).reshape(
                (self.nws, self.num_genes))
            child2 = np.concatenate((parent2.flatten()[:point], parent1.flatten()[point:])).reshape(
                (self.nws, self.num_genes))
            return child1, child2
        return parent1, parent2

    def mutate(self, individual):
        if np.random.rand() < self.mutation_rate:
            point = np.random.randint(self.nws * self.num_genes)
            individual_flat = individual.flatten()
            individual_flat[point] = 1 - individual_flat[point]
            return individual_flat.reshape((self.nws, self.num_genes))
        return individual

    def optimize(self):
        pop = self.initialize_population()
        pareto_solutions = []
        pareto_costs = []
        pareto_contributions = []
        pareto_bmp_implementations = []
        all_costs = []
        all_contributions = []
        self.best_contributions = []
        self.best_costs = []

        for gen, pop, fronts, scores in evolve(self, pop, self.evaluate_population):
            total_contributions, total_costs, bmp_implementation, _ = scores
            all_costs.extend(total_costs.tolist())
            all_contributions.extend(total_contributions.tolist())
            
            if fronts:
                first_front = fronts[0]
                for idx in first_front:
                    if (total_costs[idx], total_contributions[idx]) in zip(pareto_costs, pareto_contributions):
                        continue
                    is_dominated = False
                    for i in range(len(pareto_solutions)):
                        if (pareto_costs[i] <= total_costs[idx] and 
                            pareto_contributions[i] <= total_contributions[idx] and
                            (pareto_costs[i] < total_costs[idx] or pareto_contributions[i] < total_contributions[idx])):
                            is_dominated = True
                            break
                    if not is_dominated:
                        to_remove = []
                        for i in range(len(pareto_solutions)):
                            if (total_costs[idx] <= pareto_costs[i] and 
                                total_contributions[idx] <= pareto_contributions[i] and
                                (total_costs[idx] < pareto_costs[i] or total_contributions[idx] < pareto_contributions[i])):
                                to_remove.append(i)
                        for i in reversed(to_remove):
                            pareto_solutions.pop(i)
                            pareto_costs.pop(i)
                            pareto_contributions.pop(i)
                            pareto_bmp_implementations.pop(i)
                        pareto_solutions.append(pop[idx])
                        pareto_costs.append(total_costs[idx])
                        pareto_contributions.append(total_contributions[idx])
                        pareto_bmp_implementations.append(bmp_implementation[idx])

            if fronts:
                first_front = fronts[0]
                constraint_threshold = 513883.9717
                feasible_count = sum(1 for i in first_front if total_contributions[i] < constraint_threshold)
                print(f"Generation {gen}: Pareto front contains {len(first_front)} solutions")
                print(f"  Cost range: [{min([total_costs[i] for i in first_front]):.2f}, {max([total_costs[i] for i in first_front]):.2f}]")
                print(f"  Contribution range: [{min([total_contributions[i] for i in first_front]):.2f}, {max([total_contributions[i] for i in first_front]):.2f}]")
                print(f"  Feasible solutions (contribution < 513883.9717): {feasible_count}/{len(first_front)}")

        constraint_threshold = 513883.9717
        feasible_pareto = [i for i in range(len(pareto_solutions)) if pareto_contributions[i] < constraint_threshold]
        print(f"\nFinal Pareto front contains {len(pareto_solutions)} solutions:")
        print(f"  Feasible solutions (contribution < 513883.9717): {len(feasible_pareto)}/{len(pareto_solutions)}")
        for i in range(len(pareto_solutions)):
            feasible_mark = "✓" if pareto_contributions[i] < constraint_threshold else "✗"
            print(f"  Solution {i+1} [{feasible_mark}]: Cost = {pareto_costs[i]:.2f}, Contribution = {pareto_contributions[i]:.2f}")

        if pareto_solutions:
            constraint_threshold = 513883.9717
            pareto_costs_array = np.array(pareto_costs)
            pareto_contrib_array = np.array(pareto_contributions)
            baseline = self.obj.baseline_total_contribution
            reduction = baseline - pareto_contrib_array
            efficiency = reduction / (pareto_costs_array + 1e-9)
            
            feasible_mask = pareto_contrib_array < constraint_threshold
            if np.any(feasible_mask):
                feasible_efficiency = efficiency.copy()
                feasible_efficiency[~feasible_mask] = -np.inf
                best_idx = int(np.argmax(feasible_efficiency))
            else:
                best_idx = int(np.argmax(efficiency))
            return (pareto_solutions[best_idx], pareto_costs[best_idx], pareto_contributions[best_idx],
                    pareto_bmp_implementations[best_idx], pareto_solutions, pareto_costs, pareto_contributions,
                    all_costs, all_contributions, baseline)
        else:
            total_contributions, total_costs, bmp_implementation, _ = self.evaluate_population(pop)
            fronts, _ = self.non_dominated_sort(pop, total_costs, total_contributions)
            if fronts and fronts[0]:
                idx = fronts[0][0]
                return (pop[idx], total_costs[idx], total_contributions[idx], bmp_implementation[idx], 
                        [pop[idx]], [total_costs[idx]], [total_contributions[idx]], 
                        all_costs, all_contributions, self.obj.baseline_total_contribution)
            else:
                return None, None, None, None, [], [], [], [], [], self.obj.baseline_total_contribution


# ==========================================
# Main program
# ==========================================

# 1. Instantiate Model (Load data)
model = WatershedModel(targetwatershed, Path)

# 2. Instantiate OBJ using Model
obj = OBJ(model)

# 3. Instantiate NSGA2 for OBJ
nsga2 = NSGA2(obj, pop_size=100, n_gen=500, crossover_rate=0.9, mutation_rate=0.2)

# Run NSGA-II optimization
best_solution, best_cost, best_contribution, best_bmp_implementation, pareto_solutions, pareto_costs, pareto_contributions, all_costs, all_contributions, baseline_total = nsga2.optimize()

# Print BMP configurations for each subwatershed in the selected solution
if best_solution is not None:
    reduction = baseline_total - best_contribution
    eff = reduction / (best_cost + 1e-9)
    constraint_threshold = 513883.9717
    is_feasible = best_contribution < constraint_threshold
    feasible_mark = "✓" if is_feasible else "✗"
    
    print("\n" + "="*70)
    print("BMP configurations for the feasible Pareto solution with the highest reduction per unit cost")
    print("="*70)
    print(f"  Constraint: Post-reduction contribution < 513883.9717")
    print(f"  Constraint satisfied: {feasible_mark} {'Satisfied' if is_feasible else 'Not satisfied'}")
    print(f"  Total cost: {best_cost:.2f}")
    print(f"  Reduction: {reduction:.2f}")
    print(f"  Total post-reduction contribution: {best_contribution:.2f}")
    print(f"  Reduction per unit cost: {eff:.6f}")
    print(f"\nBMP configurations:")
    
    for i in range(model.nws):
        bmps = best_bmp_implementation[i]
        if bmps:
            eng_bmps = [b for b in bmps if b in model.BMP_TYPES_ENG]
            mgt_bmps = [b for b in bmps if b in model.BMP_TYPES_MGT]
            
            output_parts = []
            if eng_bmps:
                output_parts.append(f"Engineering: {', '.join(eng_bmps)}")
            if mgt_bmps:
                output_parts.append(f"Management: {', '.join(mgt_bmps)}")
            
            output_str = " | ".join(output_parts)
            
            print(f"  Subwatershed  {i + 1:02d} Implemented BMPs: {output_str}")
        else:
            print(f"  Subwatershed  {i + 1:02d} Implemented BMPs: None")
    print("="*70)

# Plot the Pareto front
if pareto_costs and pareto_contributions:
    sorted_indices = np.argsort(pareto_costs)
    sorted_costs = np.array([pareto_costs[i] for i in sorted_indices])
    sorted_contributions = np.array([pareto_contributions[i] for i in sorted_indices])
    
    plt.figure(figsize=(10, 7))
    
    if all_costs and all_contributions:
        plt.scatter(all_costs, all_contributions, c='blue', s=20, alpha=0.3,
                    edgecolors='none', label='All Solutions', zorder=1)
    
    if len(sorted_costs) >= 3:
        def log_func(x, a, b, c):
            return a - b * np.log(x + c)
        
        x_smooth = np.linspace(sorted_costs.min(), sorted_costs.max(), 500)
        
        try:
            a_init = np.max(sorted_contributions)
            b_init = (np.max(sorted_contributions) - np.min(sorted_contributions)) / np.log((np.max(sorted_costs) + 1) / (np.min(sorted_costs) + 1) + 1e-10)
            c_init = max(0, -np.min(sorted_costs) + 1)
            
            bounds = ([0, 0, -np.min(sorted_costs) + 0.1], 
                      [np.inf, np.inf, np.inf])
            
            popt, _ = curve_fit(log_func, sorted_costs, sorted_contributions, 
                              p0=[a_init, b_init, c_init], 
                              bounds=bounds,
                              maxfev=5000)
            
            y_smooth = log_func(x_smooth, *popt)
            
            if np.any(np.diff(y_smooth) > 0):
                popt[1] = abs(popt[1]) * 1.1
                y_smooth = log_func(x_smooth, *popt)
            
            plt.plot(x_smooth, y_smooth, 'r-', linewidth=2.5, alpha=0.9, 
                    label='Pareto Front Curve (Log Fit)', zorder=2)
            
        except Exception as e:
            try:
                from scipy.interpolate import PchipInterpolator
                pchip = PchipInterpolator(sorted_costs, sorted_contributions)
                y_smooth = pchip(x_smooth)
                plt.plot(x_smooth, y_smooth, 'r-', linewidth=2.5, alpha=0.9, 
                        label='Pareto Front Curve', zorder=2)
            except:
                y_monotonic = np.array(sorted_contributions)
                for i in range(len(y_monotonic) - 2, -1, -1):
                    if y_monotonic[i] < y_monotonic[i + 1]:
                        y_monotonic[i] = y_monotonic[i + 1]
                f = interp1d(sorted_costs, y_monotonic, kind='linear', 
                            fill_value='extrapolate', assume_sorted=True)
                y_smooth = f(x_smooth)
                for i in range(1, len(y_smooth)):
                    if y_smooth[i] > y_smooth[i-1]:
                        y_smooth[i] = y_smooth[i-1]
                plt.plot(x_smooth, y_smooth, 'r-', linewidth=2.5, alpha=0.9, 
                        label='Pareto Front Curve', zorder=2)
    elif len(sorted_costs) == 2:
        f = interp1d(sorted_costs, sorted_contributions, kind='linear', 
                   fill_value='extrapolate', assume_sorted=True)
        x_smooth = np.linspace(sorted_costs.min(), sorted_costs.max(), 200)
        y_smooth = f(x_smooth)
        plt.plot(x_smooth, y_smooth, 'r-', linewidth=2.5, alpha=0.9, 
                label='Pareto Front Curve', zorder=2)
    
    plt.scatter(sorted_costs, sorted_contributions, c='yellow', s=60, alpha=0.9,
                edgecolors='goldenrod', linewidths=1.2,
                label='Pareto Optimal Solutions', zorder=3)
    
    if best_solution is not None:
        constraint_threshold = 513883.9717
        reduction = baseline_total - best_contribution
        eff = reduction / (best_cost + 1e-9)
        is_feasible = best_contribution < constraint_threshold
        marker_color = 'green' if is_feasible else 'orange'
        edge_color = 'darkgreen' if is_feasible else 'darkorange'
        feasible_text = '(Feasible)' if is_feasible else '(Infeasible)'
        label_text = f'Best Cost-Effectiveness {feasible_text}\n(Reduction/Cost={eff:.6f})'
        
        plt.scatter(best_cost, best_contribution,
                    c=marker_color, s=300, marker='*', edgecolors=edge_color, linewidths=2.5,
                    label=label_text, zorder=5)
    
    plt.xlabel('Total Cost', fontsize=13, fontweight='bold')
    plt.ylabel('Total Contribution', fontsize=13, fontweight='bold')
    plt.title('Pareto Front Curve\n(Bi-objective Optimization: Minimize Cost vs Minimize Contribution)', 
              fontsize=15, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    plt.legend(loc='best', fontsize=10, framealpha=0.9)
    plt.tight_layout()
    output_path = os.path.join(Path, 'Pareto_Front.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\nPareto front curve saved to: {output_path}")
    plt.show()
else:
    print("\nWarning: No Pareto optimal solutions found, cannot plot Pareto front curve")
    
    if all_costs and all_contributions:
        plt.figure(figsize=(10, 7))
        plt.scatter(all_costs, all_contributions, c='blue', s=30, alpha=0.5, 
                    edgecolors='darkblue', linewidths=0.5, label='All Solutions', zorder=1)
        plt.xlabel('Total Cost', fontsize=13, fontweight='bold')
        plt.ylabel('Total Contribution', fontsize=13, fontweight='bold')
        plt.title('All Solutions\n(Bi-objective Optimization: Minimize Cost vs Minimize Contribution)', 
                  fontsize=15, fontweight='bold', pad=20)
        plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
        plt.legend(loc='best', fontsize=10, framealpha=0.9)
        plt.tight_layout()
        output_path = os.path.join(Path, 'All_Solutions.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"All solutions plot saved to: {output_path}")
        plt.show()