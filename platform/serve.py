"""
Platform Server for Active Inference Knowledge Environment

Provides a web interface for accessing the knowledge repository, running
simulations, and exploring Active Inference concepts interactively.
"""

import logging
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from active_inference.knowledge import (
    ContentType,
    DifficultyLevel,
    KnowledgeRepository,
    KnowledgeRepositoryConfig,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__,
           template_folder=Path(__file__).parent.parent / "platform" / "templates",
           static_folder=Path(__file__).parent.parent / "platform" / "static")

# Initialize knowledge repository
project_root = Path(__file__).parent.parent
knowledge_config = KnowledgeRepositoryConfig(
    root_path=project_root / "knowledge",
    auto_index=True
)
# Ensure root_path is a Path object
knowledge_config.root_path = Path(knowledge_config.root_path)
knowledge_repo = KnowledgeRepository(knowledge_config)


@app.route('/')
def index():
    """Main platform homepage"""
    try:
        # Get repository statistics
        stats = knowledge_repo.get_statistics()

        # Get available learning paths
        learning_paths = knowledge_repo.get_learning_paths()

        return render_template('index.html',
                             stats=stats,
                             learning_paths=learning_paths,
                             title="Active Inference Knowledge Environment")
    except Exception as e:
        logger.error(f"Error loading index: {e}")
        return render_template('error.html', error='An unexpected error occurred. See the server log for details.')


@app.route('/learn')
def learn():
    """Learning interface"""
    try:
        # Get learning paths by difficulty
        beginner_paths = knowledge_repo.get_learning_paths(
            difficulty=DifficultyLevel.BEGINNER
        )
        intermediate_paths = knowledge_repo.get_learning_paths(
            difficulty=DifficultyLevel.INTERMEDIATE
        )
        advanced_paths = knowledge_repo.get_learning_paths(
            difficulty=DifficultyLevel.ADVANCED
        )

        return render_template('learn.html',
                             beginner_paths=beginner_paths,
                             intermediate_paths=intermediate_paths,
                             advanced_paths=advanced_paths,
                             title="Learning Paths")
    except Exception as e:
        logger.error(f"Error loading learning paths: {e}")
        return render_template('error.html', error='An unexpected error occurred. See the server log for details.')


@app.route('/learn/<path_id>')
def learning_path(path_id: str):
    """Display specific learning path"""
    try:
        path = knowledge_repo.get_learning_path(path_id)
        if not path:
            return render_template('error.html', error=f"Learning path '{path_id}' not found"), 404

        # Validate the path
        validation = knowledge_repo.validate_learning_path(path_id)

        # Get path nodes with details
        path_nodes = []
        for node_id in path.nodes:
            node = knowledge_repo.get_node(node_id)
            if node:
                path_nodes.append(node)

        return render_template('learning_path.html',
                             path=path,
                             path_nodes=path_nodes,
                             validation=validation,
                             title=f"Learning Path: {path.name}")
    except Exception as e:
        logger.error(f"Error loading learning path {path_id}: {e}")
        return render_template('error.html', error='An unexpected error occurred. See the server log for details.')


@app.route('/search')
def search():
    """Search interface"""
    query = request.args.get('q', '')
    content_type = request.args.get('type', '')
    difficulty = request.args.get('difficulty', '')

    try:
        # Build search filters
        content_types = []
        if content_type:
            type_mapping = {
                'foundation': ContentType.FOUNDATION,
                'mathematics': ContentType.MATHEMATICS,
                'implementation': ContentType.IMPLEMENTATION,
                'application': ContentType.APPLICATION,
            }
            matched_type = type_mapping.get(content_type)
            if matched_type is not None:
                content_types = [matched_type]

        difficulties = []
        if difficulty:
            difficulty_mapping = {
                'beginner': DifficultyLevel.BEGINNER,
                'intermediate': DifficultyLevel.INTERMEDIATE,
                'advanced': DifficultyLevel.ADVANCED,
                'expert': DifficultyLevel.EXPERT,
            }
            matched_difficulty = difficulty_mapping.get(difficulty)
            if matched_difficulty is not None:
                difficulties = [matched_difficulty]

        # Perform search
        results = knowledge_repo.search(
            query=query,
            content_types=content_types or None,
            difficulty=difficulties or None,
            limit=50,
        )

        return render_template('search.html',
                             query=query,
                             results=results,
                             total_results=len(results),
                             title=f"Search Results: {query}" if query else "Search")
    except Exception as e:
        logger.error(f"Error performing search: {e}")
        return render_template('error.html', error='An unexpected error occurred. See the server log for details.')


@app.route('/knowledge/<node_id>')
def knowledge_node(node_id: str):
    """Display specific knowledge node"""
    try:
        node = knowledge_repo.get_node(node_id)
        if not node:
            return render_template('error.html', error=f"Knowledge node '{node_id}' not found"), 404

        # Get prerequisite graph
        prereq_graph = knowledge_repo.get_prerequisites_graph(node_id)

        return render_template('knowledge_node.html',
                             node=node,
                             prereq_graph=prereq_graph,
                             title=node.title)
    except Exception as e:
        logger.error(f"Error loading knowledge node {node_id}: {e}")
        return render_template('error.html', error='An unexpected error occurred. See the server log for details.')


@app.route('/api/knowledge/graph')
def api_knowledge_graph():
    """API endpoint for knowledge graph data"""
    try:
        graph = knowledge_repo.export_knowledge_graph(format='json')
        return jsonify(graph)
    except Exception as e:
        logger.error(f"Error exporting knowledge graph: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/knowledge/stats')
def api_knowledge_stats():
    """API endpoint for repository statistics"""
    try:
        stats = knowledge_repo.get_statistics()
        return jsonify(stats)
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/search')
def api_search():
    """API endpoint for search functionality"""
    try:
        query = request.args.get('q', '')
        limit = int(request.args.get('limit', 10))

        results = knowledge_repo.search(query=query, limit=limit)

        # Convert to JSON-serializable format
        results_data = []
        for node in results:
            results_data.append({
                'id': node.id,
                'title': node.title,
                'content_type': node.content_type.value,
                'difficulty': node.difficulty.value,
                'description': node.description,
                'tags': node.tags,
                'learning_objectives': node.learning_objectives
            })

        return jsonify({
            'query': query,
            'total_results': len(results_data),
            'results': results_data
        })
    except Exception as e:
        logger.error(f"Error in API search: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/visualize')
def visualize():
    """Visualization interface"""
    try:
        return render_template('visualize.html',
                             title="Visualization Tools")
    except Exception as e:
        logger.error(f"Error loading visualization: {e}")
        return render_template('error.html', error='An unexpected error occurred. See the server log for details.')


@app.route('/research')
def research():
    """Research tools interface"""
    try:
        return render_template('research.html',
                             title="Research Tools")
    except Exception as e:
        logger.error(f"Error loading research tools: {e}")
        return render_template('error.html', error='An unexpected error occurred. See the server log for details.')


@app.route('/about')
def about():
    """About page"""
    try:
        return render_template('about.html',
                             title="About")
    except Exception as e:
        logger.error(f"Error loading about page: {e}")
        return render_template('error.html', error='An unexpected error occurred. See the server log for details.')


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return render_template('error.html', error="Page not found"), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {error}")
    return render_template('error.html', error="Internal server error"), 500


def main():
    """Main server entry point"""
    # Start the server
    print("🚀 Starting Active Inference Knowledge Platform")
    print("📚 Knowledge repository loaded")
    print(f"   - Nodes: {len(knowledge_repo._nodes)}")
    print(f"   - Paths: {len(knowledge_repo._paths)}")
    print()
    print("🌐 Web interface available at: http://localhost:5000")
    print("📖 API endpoints available at: http://localhost:5000/api/")
    print()
    print("Press Ctrl+C to stop the server")
    print()

    try:
        app.run(host='0.0.0.0', port=5000, debug=os.environ.get('FLASK_DEBUG') == '1')
    except KeyboardInterrupt:
        print("\n👋 Shutting down server...")
    except Exception as e:
        logger.error(f"Server error: {e}")
        print(f"\n❌ Server error: {e}")


if __name__ == "__main__":
    main()
