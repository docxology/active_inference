Visualization System
====================

Interactive visualization tools for Active Inference concepts, models, and data.
This comprehensive visualization system provides multiple ways to explore and
understand active inference principles and applications.

.. toctree::
   :maxdepth: 2
   :caption: Visualization Sections:

   diagrams/README
   dashboards/README
   animations/README
   comparative/README

Overview
--------

The visualization system offers:

👁️ **Interactive Diagrams**
   Dynamic concept visualizations and flowcharts

📊 **Simulation Dashboards**
   Real-time model exploration and parameter tuning

🎬 **Educational Animations**
   Step-by-step process demonstrations

🔍 **Comparative Analysis**
   Side-by-side model and method comparisons

Core Features
-------------

Interactive Exploration
~~~~~~~~~~~~~~~~~~~~~~~

Explore concepts through interaction:

.. code-block:: python

   from active_inference.visualization import ConceptExplorer

   # Create interactive diagram
   explorer = ConceptExplorer()
   explorer.show_concept("free_energy_principle")
   explorer.interactive_mode()

Real-time Dashboards
~~~~~~~~~~~~~~~~~~~~

Monitor simulations and experiments:

.. code-block:: python

   from active_inference.visualization import SimulationDashboard

   # Create dashboard
   dashboard = SimulationDashboard()
   dashboard.add_metric("free_energy", "line")
   dashboard.add_metric("belief_precision", "heatmap")
   dashboard.start()

Educational Animations
~~~~~~~~~~~~~~~~~~~~~~

Learn through animated explanations:

.. code-block:: python

   from active_inference.visualization import LearningAnimation

   # Create educational animation
   anim = LearningAnimation("bayesian_inference")
   anim.add_step("prior_belief", "Show prior distribution")
   anim.add_step("likelihood", "Add likelihood function")
   anim.add_step("posterior", "Compute posterior")
   anim.play()

Comparative Analysis
~~~~~~~~~~~~~~~~~~~~

Compare models and methods:

.. code-block:: python

   from active_inference.visualization import ModelComparison

   # Compare different models
   comparison = ModelComparison()
   comparison.add_model("active_inference", results_ai)
   comparison.add_model("kalman_filter", results_kf)
   comparison.add_model("particle_filter", results_pf)
   comparison.show_metrics(["accuracy", "efficiency", "robustness"])

Command Line Tools
------------------

The CLI lists the supported visualization commands. Their current handlers
print implementation status.

.. code-block:: bash

   ai-visualize --help
   ai-visualize concepts

Integration
-----------

Seamless integration with other tools:

.. code-block:: python

   # Integrated workflow
   from active_inference import KnowledgeRepository, VisualizationEngine

   repo = KnowledgeRepository()
   viz = VisualizationEngine()

   # Get knowledge content
   concept = repo.get_node("free_energy")

   # Visualize automatically
   viz.render_concept(concept)
   viz.add_interactions()

Export Options
--------------

Multiple export formats:

.. code-block:: python

   # Export visualizations
   dashboard.export("report.pdf")
   animation.export("tutorial.mp4")
   diagram.export("presentation.svg")

   # Web-ready formats
   dashboard.export("web/index.html")
   diagram.export("web/concept.json")

Customization
-------------

Highly customizable visualizations:

.. code-block:: python

   # Custom styling
   viz.set_theme("dark")
   viz.set_colorscheme("scientific")
   viz.set_layout("hierarchical")

   # Custom interactions
   viz.add_hover_tooltips()
   viz.add_click_handlers()
   viz.add_zoom_controls()

Best Practices
--------------

Effective visualization guidelines:

1. **Choose appropriate visualization** type for your data
2. **Use consistent color schemes** for related concepts
3. **Provide interactive elements** for exploration
4. **Include clear labels** and legends
5. **Consider accessibility** in color choices
6. **Optimize performance** for large datasets

Performance
-----------

Optimized for performance:

- **WebGL rendering** for smooth animations
- **Efficient algorithms** for large graphs
- **Caching system** for repeated visualizations
- **Streaming updates** for real-time data

Getting Started
---------------

Inspect the available options with ``ai-visualize --help``.

.. seealso::

   For learning resources, see :doc:`../knowledge/index`.
   For research tools, see :doc:`../research/index`.
   For application examples, see :doc:`../applications/index`.




