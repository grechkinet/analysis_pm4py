### Core Analysis Capabilities
- **Basic Statistics**: Case count, event count, activity frequency analysis
- **Activity Duration Analysis**: Time spent on individual activities
- **End-to-End Process Time**: Complete process duration analysis
- **Process Discovery**: Automated process model generation using multiple algorithms

### Process Discovery Algorithms
- **Directly Follows Graph (DFG)**: Frequency-based process flow analysis
- **Inductive Miner**: Process tree and Petri net generation
- **Heuristics Miner**: Process map visualization with dependency analysis

### Visualization Features
- Activity frequency charts
- Events per case distribution
- Case duration histograms
- Process flow diagrams (Petri nets, Heuristics nets)
- Automated report generation

## Usage

### Command Line Interface

#### Analyze All Processes in a Directory
```bash
python process_analysis.py --input-dir /path/to/jxes/files --output-dir results
```

#### Analyze a Single Process File
```bash
python process_analysis.py --single-file /path/to/process.jxes --output-dir results
```

#### Default Usage (uses built-in sample data)
```bash
python process_analysis.py
```

### Programmatic Usage

```python
from simple_process_analysis import SimpleProcessAnalyzer

# Initialize analyzer
analyzer = SimpleProcessAnalyzer("path/to/process.jxes")

# Load and analyze
analyzer.load_log()
basic_stats = analyzer.analyze_basic_statistics()
activity_stats = analyzer.analyze_activity_duration()
e2e_stats = analyzer.analyze_end_to_end_time()
discovery_stats = analyzer.discover_process_network()

# Generate visualizations
analyzer.create_simple_visualizations()

# Save comprehensive report
report = analyzer.generate_report(basic_stats, activity_stats, e2e_stats, discovery_stats)
analyzer.save_report(report, "output_directory")
```

## Output Files

The tool generates several types of output files:

### Analysis Reports
- `{process_name}_simple_analysis.json`: Comprehensive analysis results
- `summary_report.json`: Overview of all analyzed processes

### Visualizations
- `{process_name}_activity_frequency.png`: Activity frequency bar chart
- `{process_name}_events_per_case.png`: Events per case distribution
- `{process_name}_case_duration.png`: Case duration histogram
- `{process_name}_heuristics_net.png`: Heuristics miner process map
- `{process_name}_petri_net.png`: Petri net visualization

## Sample Data

The project includes sample JXES files representing different business processes:

- **Änderungen.jxes**: Change management process
- **Buchungsvorgang.jxes**: Booking process
- **Reise_Planung.jxes**: Travel planning process
- **Service_emails.jxes**: Customer service email process
- **Storno_Kunde.jxes**: Customer cancellation process

## Analysis Metrics

### Basic Statistics
- Total number of cases
- Total number of events
- Number of unique activities
- Events per case (median, average)
- Most frequent activities

### Duration Analysis
- Activity-level duration statistics
- End-to-end process time
- Case duration distribution
- Process performance metrics

### Process Discovery
- Process flow patterns
- Activity dependencies
- Process bottlenecks identification
- Model complexity metrics
