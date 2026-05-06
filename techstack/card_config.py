# Configuration for card-based UI components

# Card display settings
CARD_CONFIG = {
    "max_cards_per_page": 10,
    "max_response_preview_length": 300,
    "enable_animations": True,
    "show_timestamps": True,
    "show_file_info": True,
    "enable_code_execution": True,
    "auto_expand_current_response": True,
}

# Card color themes
CARD_THEMES = {
    "primary": {
        "gradient": "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
        "shadow": "rgba(102, 126, 234, 0.2)",
        "hover_shadow": "rgba(102, 126, 234, 0.4)",
    },
    "success": {
        "gradient": "linear-gradient(135deg, #4CAF50 0%, #45a049 100%)",
        "shadow": "rgba(76, 175, 80, 0.2)",
        "hover_shadow": "rgba(76, 175, 80, 0.4)",
    },
    "warning": {
        "gradient": "linear-gradient(135deg, #FF9800 0%, #F57C00 100%)",
        "shadow": "rgba(255, 152, 0, 0.2)",
        "hover_shadow": "rgba(255, 152, 0, 0.4)",
    },
    "visualization": {
        "gradient": "linear-gradient(135deg, #FF6B6B 0%, #4ECDC4 100%)",
        "shadow": "rgba(255, 107, 107, 0.2)",
        "hover_shadow": "rgba(255, 107, 107, 0.4)",
    }
}

# Icon mappings
ICONS = {
    "question": "🔍",
    "answer": "💡",
    "code": "💻",
    "file": "📄",
    "sheet": "📊",
    "timestamp": "🕒",
    "visualization": "📈",
    "like": "👍",
    "dislike": "👎",
    "copy": "📋",
    "download": "💾",
    "run_code": "▶️",
    "expand": "🔽",
    "collapse": "🔼",
    "filter": "🔍",
    "export": "📤",
    "analytics": "📊",
    "chat": "💬",
    "clear": "🗑️",
    "settings": "⚙️"
}

# Response type classification
RESPONSE_TYPES = {
    "visualization": {
        "keywords": ["plot", "chart", "graph", "visualize", "histogram", "scatter", "bar chart"],
        "color": "visualization",
        "icon": ICONS["visualization"]
    },
    "analysis": {
        "keywords": ["analyze", "analysis", "statistics", "stats", "summary", "describe"],
        "color": "primary",
        "icon": "📊"
    },
    "code": {
        "keywords": ["code", "python", "function", "script"],
        "color": "success",
        "icon": ICONS["code"]
    },
    "general": {
        "keywords": [],
        "color": "primary",
        "icon": ICONS["answer"]
    }
}

def get_response_type(question: str, answer: str) -> str:
    """Determine the type of response based on content"""
    question_lower = question.lower()
    answer_lower = answer.lower()
    
    # Check for code blocks first
    if "```" in answer:
        return "code"
    
    # Check for visualization requests
    for response_type, config in RESPONSE_TYPES.items():
        if any(keyword in question_lower for keyword in config["keywords"]):
            return response_type
    
    return "general"

def get_card_theme(response_type: str) -> dict:
    """Get the theme configuration for a response type"""
    if response_type == "code" or "```" in response_type:
        return CARD_THEMES["visualization"]
    elif response_type == "analysis":
        return CARD_THEMES["primary"]
    elif response_type == "visualization":
        return CARD_THEMES["visualization"]
    else:
        return CARD_THEMES["primary"]

# Export settings
EXPORT_FORMATS = {
    "json": {
        "extension": ".json",
        "mime_type": "application/json",
        "icon": "📄"
    },
    "csv": {
        "extension": ".csv",
        "mime_type": "text/csv",
        "icon": "📊"
    },
    "excel": {
        "extension": ".xlsx",
        "mime_type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "icon": "📈"
    },
    "markdown": {
        "extension": ".md",
        "mime_type": "text/markdown",
        "icon": "📝"
    }
}