import os
import argparse
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import jxes
import pm4py
from pm4py.objects.log.obj import EventLog
from pm4py.algo.discovery.dfg import algorithm as dfg_discovery
from pm4py.algo.discovery.inductive import algorithm as inductive_miner
from pm4py.algo.discovery.heuristics import algorithm as heuristics_miner
from pm4py.objects.conversion.process_tree import converter as pt_converter
import matplotlib.pyplot as plt
import seaborn as sns
import json
import re

# Visualization imports
try:
    from pm4py.visualization.heuristics_net import visualizer as hn_visualizer
except Exception:
    hn_visualizer = None
try:
    from pm4py.visualization.petri_net import visualizer as pn_visualizer
except Exception:
    pn_visualizer = None

class SimpleProcessAnalyzer:
    def __init__(self, jxes_file_path):
        """
        Initialize simple process analyzer
        
        Args:
            jxes_file_path (str): Path to JXES file
        """
        self.jxes_file_path = jxes_file_path
        self.log = None
        self.df = None
        self.process_name = os.path.basename(jxes_file_path).replace('.jxes', '')
        self.output_dir = None
        
    def normalize_activity_name(self, activity_name):
        """
        Normalize activity names to handle whitespace and common issues
        """
        if not activity_name:
            return activity_name
            
        # Strip leading/trailing whitespace
        normalized = activity_name.strip()
        
        # Replace NBSP (\xa0) with regular space
        normalized = normalized.replace('\xa0', ' ')
        
        # Replace multiple spaces with single space
        normalized = re.sub(r'\s+', ' ', normalized)
        
        return normalized
    
    def normalize_dataframe_activities(self):
        """
        Normalize all activity names in the dataframe
        """
        if self.df is not None and 'concept:name' in self.df.columns:
            print("Normalizing activity names...")
            original_count = len(self.df['concept:name'].unique())
            self.df['concept:name'] = self.df['concept:name'].apply(self.normalize_activity_name)
            normalized_count = len(self.df['concept:name'].unique())
            print(f"Activity names normalized: {original_count} -> {normalized_count} unique activities")
        
    def load_log(self):
        """Load JXES log"""
        try:
            print(f"Loading log from {self.jxes_file_path}...")
            self.log = jxes.read_jxes(self.jxes_file_path)
            print(f"Successfully loaded log with {len(self.log)} traces")
            
            # Convert to DataFrame for easier analysis
            self.df = pm4py.convert_to_dataframe(self.log)
            
            # Parse timestamps robustly and clean
            if 'time:timestamp' in self.df.columns:
                self.df['time:timestamp'] = pd.to_datetime(self.df['time:timestamp'], errors='coerce')
                self.df = self.df.dropna(subset=['time:timestamp'])
                # Sort by case and timestamp
                if 'case:concept:name' in self.df.columns:
                    self.df = self.df.sort_values(['case:concept:name', 'time:timestamp'])
            print(f"Converted to DataFrame with {len(self.df)} events")
            
            # Normalize activity names
            self.normalize_dataframe_activities()
            
        except Exception as e:
            print(f"Error loading log: {e}")
            raise

    def analyze_basic_statistics(self):
        """
        Analyze basic log statistics
        """
        print(f"\n=== Basic Statistics for {self.process_name} ===")
        
        if self.df is None:
            raise ValueError("Log not loaded. Call load_log() first")
        
        # Basic log statistics
        num_cases = len(self.df['case:concept:name'].unique())
        num_events = len(self.df)
        num_activities = len(self.df['concept:name'].unique())
        
        # Events per case analysis
        events_per_case = self.df.groupby('case:concept:name').size()
        median_events_per_case = events_per_case.median()
        avg_events_per_case = events_per_case.mean()
        
        # Case duration analysis
        case_durations = []
        for case_id in self.df['case:concept:name'].unique():
            case_events = self.df[self.df['case:concept:name'] == case_id]
            if len(case_events) > 0:
                start_time = case_events['time:timestamp'].min()
                end_time = case_events['time:timestamp'].max()
                duration = (end_time - start_time).total_seconds()
                case_durations.append(duration)
        
        if case_durations:
            median_case_duration = np.median(case_durations)
            avg_case_duration = np.mean(case_durations)
            min_case_duration = min(case_durations)
            max_case_duration = max(case_durations)
        else:
            median_case_duration = avg_case_duration = min_case_duration = max_case_duration = 0
        
        # Activity frequency
        activity_frequency = self.df['concept:name'].value_counts()
        most_frequent_activity = activity_frequency.index[0] if len(activity_frequency) > 0 else "N/A"
        most_frequent_count = activity_frequency.iloc[0] if len(activity_frequency) > 0 else 0
        
        stats = {
            'num_cases': num_cases,
            'num_events': num_events,
            'num_activities': num_activities,
            'median_events_per_case': median_events_per_case,
            'avg_events_per_case': avg_events_per_case,
            'median_case_duration_seconds': median_case_duration,
            'median_case_duration_formatted': str(timedelta(seconds=int(median_case_duration))),
            'avg_case_duration_seconds': avg_case_duration,
            'avg_case_duration_formatted': str(timedelta(seconds=int(avg_case_duration))),
            'min_case_duration_seconds': min_case_duration,
            'min_case_duration_formatted': str(timedelta(seconds=int(min_case_duration))),
            'max_case_duration_seconds': max_case_duration,
            'max_case_duration_formatted': str(timedelta(seconds=int(max_case_duration))),
            'most_frequent_activity': most_frequent_activity,
            'most_frequent_count': most_frequent_count,
            'activity_frequency': activity_frequency.to_dict()
        }
        
        print(f"Number of cases: {num_cases}")
        print(f"Number of events: {num_events}")
        print(f"Number of activities: {num_activities}")
        print(f"Median events per case: {median_events_per_case}")
        print(f"Average events per case: {avg_events_per_case:.2f}")
        print(f"Median case duration: {stats['median_case_duration_formatted']}")
        print(f"Average case duration: {stats['avg_case_duration_formatted']}")
        print(f"Most frequent activity: {most_frequent_activity} ({most_frequent_count} times)")
        
        return stats

    def analyze_activity_duration(self):
        """
        Analyze activity duration (simplified version)
        """
        print(f"\n=== Activity Duration Analysis for {self.process_name} ===")
        
        if self.df is None:
            raise ValueError("Log not loaded. Call load_log() first")
        
        # Ensure we have timestamps
        if 'time:timestamp' not in self.df.columns:
            print("Timestamps not found in log")
            return None
        
        # Convert timestamps
        df_copy = self.df.copy()
        df_copy['time:timestamp'] = pd.to_datetime(df_copy['time:timestamp'])
        
        # Group by activity and calculate average time
        activity_stats = []
        
        for activity in df_copy['concept:name'].unique():
            activity_events = df_copy[df_copy['concept:name'] == activity]
            
            # Calculate duration of each event (time between start and complete)
            durations = []
            
            for case_id in activity_events['case:concept:name'].unique():
                case_events = activity_events[activity_events['case:concept:name'] == case_id]
                case_events = case_events.sort_values('time:timestamp')
                
                # If only one event, consider duration 0
                if len(case_events) == 1:
                    durations.append(timedelta(0))
                else:
                    # Calculate difference between first and last event of activity in case
                    duration = case_events['time:timestamp'].iloc[-1] - case_events['time:timestamp'].iloc[0]
                    durations.append(duration)
            
            if durations:
                # Filter NaN values
                valid_durations = [d.total_seconds() for d in durations if not np.isnan(d.total_seconds())]
                if valid_durations:
                    avg_duration = np.mean(valid_durations)
                    median_duration = np.median(valid_durations)
                    min_duration = min(valid_durations)
                    max_duration = max(valid_durations)
                    
                    activity_stats.append({
                        'activity': activity,
                        'count': len(durations),
                        'avg_duration_seconds': avg_duration,
                        'avg_duration_formatted': str(timedelta(seconds=int(avg_duration))),
                        'median_duration_seconds': median_duration,
                        'median_duration_formatted': str(timedelta(seconds=int(median_duration))),
                        'min_duration_seconds': min_duration,
                        'min_duration_formatted': str(timedelta(seconds=int(min_duration))),
                        'max_duration_seconds': max_duration,
                        'max_duration_formatted': str(timedelta(seconds=int(max_duration)))
                    })
        
        # Sort by average time
        activity_stats.sort(key=lambda x: x['avg_duration_seconds'], reverse=True)
        
        print(f"Analyzed {len(activity_stats)} activities")
        if activity_stats:
            print(f"Longest activity: {activity_stats[0]['activity']} ({activity_stats[0]['avg_duration_formatted']})")
        
        return activity_stats

    def analyze_end_to_end_time(self):
        """
        Analyze end-to-end process time
        """
        print(f"\n=== End-to-End Time Analysis for {self.process_name} ===")
        
        if self.df is None:
            raise ValueError("Log not loaded. Call load_log() first")
        
        # Ensure we have timestamps
        if 'time:timestamp' not in self.df.columns:
            print("Timestamps not found in log")
            return None
        
        # Convert timestamps
        df_copy = self.df.copy()
        df_copy['time:timestamp'] = pd.to_datetime(df_copy['time:timestamp'])
        
        # Group by cases and calculate end-to-end time
        case_durations = []
        
        for case_id in df_copy['case:concept:name'].unique():
            case_events = df_copy[df_copy['case:concept:name'] == case_id]
            case_events = case_events.sort_values('time:timestamp')
            
            if len(case_events) > 0:
                start_time = case_events['time:timestamp'].iloc[0]
                end_time = case_events['time:timestamp'].iloc[-1]
                duration = end_time - start_time
                
                case_durations.append({
                    'case_id': case_id,
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration_seconds': duration.total_seconds(),
                    'duration_formatted': str(duration),
                    'event_count': len(case_events)
                })
        
        if case_durations:
            # Filter NaN values
            valid_durations = [c['duration_seconds'] for c in case_durations if not np.isnan(c['duration_seconds'])]
            
            if valid_durations:
                e2e_stats = {
                    'total_cases': len(case_durations),
                    'valid_cases': len(valid_durations),
                    'avg_duration_seconds': np.mean(valid_durations),
                    'avg_duration_formatted': str(timedelta(seconds=int(np.mean(valid_durations)))),
                    'median_duration_seconds': np.median(valid_durations),
                    'median_duration_formatted': str(timedelta(seconds=int(np.median(valid_durations)))),
                    'min_duration_seconds': min(valid_durations),
                    'min_duration_formatted': str(timedelta(seconds=int(min(valid_durations)))),
                    'max_duration_seconds': max(valid_durations),
                    'max_duration_formatted': str(timedelta(seconds=int(max(valid_durations)))),
                    'std_duration_seconds': np.std(valid_durations)
                }
                
                print(f"Total cases: {e2e_stats['total_cases']}")
                print(f"Average E2E time: {e2e_stats['avg_duration_formatted']}")
                print(f"Median E2E time: {e2e_stats['median_duration_formatted']}")
                print(f"Min E2E time: {e2e_stats['min_duration_formatted']}")
                print(f"Max E2E time: {e2e_stats['max_duration_formatted']}")
                
                return e2e_stats
        
        return None

    def discover_process_network(self):
        """
        Discover process network and create visualizations
        """
        print(f"\n=== Process Network Discovery for {self.process_name} ===")
        
        if self.df is None:
            raise ValueError("Log not loaded. Call load_log() first")
        
        discovery_results = {}
        
        try:
            # Convert DataFrame back to EventLog for PM4Py algorithms
            event_log = pm4py.convert_to_event_log(self.df)
            
            # Frequency DFG Discovery
            print("Generating Frequency DFG...")
            dfg_result = dfg_discovery.apply(event_log)
            if isinstance(dfg_result, tuple):
                dfg, start_activities, end_activities = dfg_result
            else:
                dfg = dfg_result
                start_activities = {}
                end_activities = {}
            
            # Convert tuple keys to strings for JSON serialization
            dfg_serializable = {str(k): v for k, v in dfg.items()}
            top_edges_serializable = [(str(k), v) for k, v in sorted(dfg.items(), key=lambda x: x[1], reverse=True)[:10]]
            
            discovery_results['dfg'] = {
                'edges_count': len(dfg),
                'start_activities': list(start_activities.keys()),
                'end_activities': list(end_activities.keys()),
                'top_edges': top_edges_serializable
            }
            
            print(f"DFG generated with {len(dfg)} edges")
            print(f"Start activities: {discovery_results['dfg']['start_activities']}")
            print(f"End activities: {discovery_results['dfg']['end_activities']}")
            
            # Inductive Miner
            print("Generating Inductive Miner model...")
            process_tree = inductive_miner.apply(event_log)
            net, initial_marking, final_marking = pt_converter.apply(process_tree)
            
            discovery_results['inductive_miner'] = {
                'places_count': len(net.places),
                'transitions_count': len(net.transitions),
                'arcs_count': len(net.arcs),
                'initial_marking': str(initial_marking),
                'final_marking': str(final_marking)
            }
            
            print(f"Inductive Miner model generated:")
            print(f"  - Places: {discovery_results['inductive_miner']['places_count']}")
            print(f"  - Transitions: {discovery_results['inductive_miner']['transitions_count']}")
            print(f"  - Arcs: {discovery_results['inductive_miner']['arcs_count']}")
            
            # Store models for visualization
            discovery_results['models'] = {
                'dfg': dfg_serializable,
                'start_activities': start_activities,
                'end_activities': end_activities,
                'has_process_tree': True,
                'has_petri_net': True
            }

            # Heuristics Miner visualization
            try:
                if hn_visualizer is not None:
                    print("Discovering Heuristics Miner net and saving visualization...")
                    heu_net = heuristics_miner.apply_heu(event_log)
                    gviz = hn_visualizer.apply(heu_net)
                    
                    # Create output directory
                    if self.output_dir:
                        os.makedirs(self.output_dir, exist_ok=True)
                        hn_path = os.path.join(self.output_dir, f"{self.process_name}_heuristics_net.png")
                        hn_visualizer.save(gviz, hn_path)
                        discovery_results['heuristics_miner'] = {
                            'visualization_path': hn_path
                        }
                        print(f"Saved heuristics miner map to {hn_path}")
                    else:
                        discovery_results['heuristics_miner'] = {'error': 'No output directory set'}
                else:
                    discovery_results['heuristics_miner'] = {'error': 'hn_visualizer not available'}
            except Exception as e_hm:
                print(f"Heuristics Miner visualization failed: {e_hm}")
                discovery_results['heuristics_miner'] = {
                    'error': str(e_hm)
                }

            # Petri Net visualization
            try:
                if pn_visualizer is not None:
                    print("Saving Petri Net visualization...")
                    gviz_pn = pn_visualizer.apply(net, initial_marking, final_marking)
                    
                    if self.output_dir:
                        os.makedirs(self.output_dir, exist_ok=True)
                        pn_path = os.path.join(self.output_dir, f"{self.process_name}_petri_net.png")
                        pn_visualizer.save(gviz_pn, pn_path)
                        discovery_results['petri_net'] = {
                            'visualization_path': pn_path
                        }
                        print(f"Saved Petri Net to {pn_path}")
                    else:
                        discovery_results['petri_net'] = {'error': 'No output directory set'}
                else:
                    discovery_results['petri_net'] = {'error': 'pn_visualizer not available'}
            except Exception as e_pn:
                print(f"Petri Net visualization failed: {e_pn}")
                discovery_results['petri_net'] = {
                    'error': str(e_pn)
                }
            
        except Exception as e:
            print(f"Error in process discovery: {e}")
            discovery_results['error'] = str(e)
        
        return discovery_results

    def create_simple_visualizations(self):
        """
        Create simple visualizations using matplotlib
        """
        print(f"\n=== Creating Simple Visualizations for {self.process_name} ===")
        
        if self.df is None:
            raise ValueError("Log not loaded. Call load_log() first")
        
        if not self.output_dir:
            print("No output directory set, skipping visualizations")
            return
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Set style
        plt.style.use('default')
        
        # 1. Activity frequency chart
        activity_counts = self.df['concept:name'].value_counts().head(15)
        
        plt.figure(figsize=(12, 8))
        activity_counts.plot(kind='bar')
        plt.title(f'Top 15 Most Frequent Activities - {self.process_name}')
        plt.xlabel('Activity')
        plt.ylabel('Frequency')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        activity_chart_path = os.path.join(self.output_dir, f"{self.process_name}_activity_frequency.png")
        plt.savefig(activity_chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved activity frequency chart to {activity_chart_path}")
        
        # 2. Events per case distribution
        events_per_case = self.df.groupby('case:concept:name').size()
        
        plt.figure(figsize=(10, 6))
        plt.hist(events_per_case, bins=20, edgecolor='black', alpha=0.7)
        plt.title(f'Distribution of Events per Case - {self.process_name}')
        plt.xlabel('Number of Events per Case')
        plt.ylabel('Number of Cases')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        events_dist_path = os.path.join(self.output_dir, f"{self.process_name}_events_per_case.png")
        plt.savefig(events_dist_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved events per case distribution to {events_dist_path}")
        
        # 3. Case duration distribution (if timestamps available)
        if 'time:timestamp' in self.df.columns:
            case_durations = []
            for case_id in self.df['case:concept:name'].unique():
                case_events = self.df[self.df['case:concept:name'] == case_id]
                if len(case_events) > 0:
                    start_time = case_events['time:timestamp'].min()
                    end_time = case_events['time:timestamp'].max()
                    duration_hours = (end_time - start_time).total_seconds() / 3600  # Convert to hours
                    case_durations.append(duration_hours)
            
            if case_durations:
                plt.figure(figsize=(10, 6))
                plt.hist(case_durations, bins=20, edgecolor='black', alpha=0.7)
                plt.title(f'Distribution of Case Duration - {self.process_name}')
                plt.xlabel('Case Duration (hours)')
                plt.ylabel('Number of Cases')
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                duration_dist_path = os.path.join(self.output_dir, f"{self.process_name}_case_duration.png")
                plt.savefig(duration_dist_path, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"Saved case duration distribution to {duration_dist_path}")

    def generate_report(self, basic_stats, activity_stats, e2e_stats, discovery_stats):
        """
        Generate analysis report
        """
        report = {
            'process_name': self.process_name,
            'analysis_timestamp': datetime.now().isoformat(),
            'basic_statistics': basic_stats,
            'activity_analysis': activity_stats,
            'end_to_end_analysis': e2e_stats,
            'process_discovery': discovery_stats
        }
        
        return report
    
    def save_report(self, report, output_dir='simple_analysis_results'):
        """
        Save report to file
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Save JSON report
        json_file = os.path.join(output_dir, f"{self.process_name}_simple_analysis.json")
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        
        print(f"Report saved to {json_file}")
    

def analyze_single_process(jxes_file_path, output_dir='simple_analysis_results'):
    """
    Analyze a single JXES file
    """
    try:
        print(f"\n{'='*60}")
        print(f"Analyzing file: {os.path.basename(jxes_file_path)}")
        print(f"{'='*60}")
        
        # Create analyzer
        analyzer = SimpleProcessAnalyzer(jxes_file_path)
        
        # Set output directory early for visualizations
        analyzer.output_dir = output_dir
        
        # Load log
        analyzer.load_log()
        
        # Analyze basic statistics
        basic_stats = analyzer.analyze_basic_statistics()
        
        # Analyze activities
        activity_stats = analyzer.analyze_activity_duration()
        
        # Analyze end-to-end time
        e2e_stats = analyzer.analyze_end_to_end_time()
        
        # Discover process network
        discovery_stats = analyzer.discover_process_network()
        
        # Create simple visualizations
        analyzer.create_simple_visualizations()
        
        # Generate report
        report = analyzer.generate_report(basic_stats, activity_stats, e2e_stats, discovery_stats)
        
        # Save report
        analyzer.save_report(report, output_dir)
        
        print(f"Analysis of file {os.path.basename(jxes_file_path)} completed successfully")
        return report
        
    except Exception as e:
        print(f"Error analyzing file {jxes_file_path}: {e}")
        return None

def analyze_all_processes(input_dir=None, output_dir='simple_analysis_results'):
    """
    Analyze all JXES files in a directory
    """
    input_dir = input_dir or "/Users/maksim/Documents/WU_WINF/Bachelor/analysis/split_by_process"
    
    # Create results directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all JXES files
    jxes_files = [f for f in os.listdir(input_dir) if f.endswith('.jxes')]
    
    print(f"Found {len(jxes_files)} JXES files for analysis:")
    for file in jxes_files:
        print(f"  - {file}")
    
    all_reports = []
    
    for jxes_file in jxes_files:
        file_path = os.path.join(input_dir, jxes_file)
        report = analyze_single_process(file_path, output_dir)
        if report:
            all_reports.append(report)
    
    # Create summary report
    create_summary_report(all_reports, output_dir)
    
    print(f"\n{'='*60}")
    print("Analysis of all processes completed!")
    print(f"Results saved in folder: {output_dir}")
    print(f"{'='*60}")

def create_summary_report(all_reports, output_dir):
    """
    Create summary report for all processes
    """
    summary = {
        'analysis_timestamp': datetime.now().isoformat(),
        'total_processes': len(all_reports),
        'processes': []
    }
    
    for report in all_reports:
        process_summary = {
            'name': report['process_name'],
            'total_cases': report['basic_statistics']['num_cases'],
            'total_events': report['basic_statistics']['num_events'],
            'total_activities': report['basic_statistics']['num_activities'],
            'avg_e2e_time': report['end_to_end_analysis']['avg_duration_formatted'] if report['end_to_end_analysis'] else 'N/A',
            'most_frequent_activity': report['basic_statistics']['most_frequent_activity']
        }
        summary['processes'].append(process_summary)
    
    # Save summary report
    summary_file = os.path.join(output_dir, 'summary_report.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    
    print(f"Summary report saved to {summary_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple Process Analysis from JXES Files")
    parser.add_argument("--input-dir", default="/Users/maksim/Documents/WU_WINF/Bachelor/analysis/split_by_process", help="Directory with .jxes files")
    parser.add_argument("--output-dir", default="simple_analysis_results", help="Output directory for reports")
    parser.add_argument("--single-file", help="Analyze a single JXES file")
    args = parser.parse_args()
    
    if args.single_file:
        analyze_single_process(args.single_file, args.output_dir)
    else:
        analyze_all_processes(args.input_dir, args.output_dir)
