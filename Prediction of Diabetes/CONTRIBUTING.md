# Contributing to Diabetes Prediction

Thank you for your interest in contributing to this project! We welcome contributions from the community. Please follow these guidelines to ensure a smooth collaboration.

## 🤝 Ways to Contribute

- Report bugs or issues
- Suggest new features or improvements
- Submit code improvements or bug fixes
- Improve documentation
- Add test cases
- Share insights or analysis

## 📋 Getting Started

### 1. Fork the Repository
Click the "Fork" button on GitHub to create your own copy of the repository.

### 2. Clone Your Fork
```bash
git clone https://github.com/yourusername/Diabetes-Prediction.git
cd Diabetes-Prediction
```

### 3. Create a Feature Branch
```bash
git checkout -b feature/your-feature-name
# or for bug fixes:
git checkout -b fix/issue-description
```

### 4. Set Up Development Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 🎯 Development Workflow

### Making Changes

1. **Make your changes** - Keep commits small and focused
2. **Test your changes** - Ensure your code works correctly
3. **Add/update documentation** - Include docstrings and comments
4. **Follow code style** - Use PEP 8 conventions

### Code Style Guidelines

- Use 4 spaces for indentation
- Maximum line length: 100 characters
- Use meaningful variable and function names
- Add docstrings to functions and classes
- Use type hints where applicable

Example:
```python
def predict_diabetes(features: np.ndarray) -> int:
    """
    Predict diabetes based on medical features.
    
    Args:
        features: Array of medical measurements
        
    Returns:
        int: Prediction (0: Non-diabetic, 1: Diabetic)
    """
    return model.predict(features)[0]
```

## 📝 Commit Messages

Follow these conventions for commit messages:

- `feat: Add new feature`
- `fix: Fix bug in module`
- `docs: Update documentation`
- `refactor: Refactor code structure`
- `test: Add or update tests`
- `chore: Update dependencies`

Example:
```bash
git commit -m "feat: Add SMOTE for class imbalance handling"
git commit -m "fix: Correct data scaling issue in preprocessing"
```

## 🔄 Submitting a Pull Request

1. **Push your changes** to your fork:
```bash
git push origin feature/your-feature-name
```

2. **Create a Pull Request** on GitHub with:
   - Clear title describing the changes
   - Detailed description of what was changed and why
   - Reference to related issues (if any)
   - Screenshots or results (if applicable)

3. **Pull Request Template:**
```markdown
## Description
Brief description of the changes made.

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Code refactoring

## Related Issues
Closes #(issue number)

## Changes Made
- Point 1
- Point 2
- Point 3

## Testing
Describe how the changes were tested.

## Checklist
- [ ] Code follows style guidelines
- [ ] Documentation is updated
- [ ] No breaking changes
- [ ] Tested locally
```

## 🐛 Reporting Issues

When reporting bugs, please include:

1. **Description** - Clear description of the issue
2. **Steps to Reproduce** - How to reproduce the bug
3. **Expected Behavior** - What should happen
4. **Actual Behavior** - What actually happens
5. **Environment** - Python version, OS, dependencies
6. **Screenshots/Logs** - Include relevant output

### Issue Template:
```markdown
## Description
Clear description of the issue.

## Steps to Reproduce
1. First step
2. Second step
3. ...

## Expected Behavior
What should happen.

## Actual Behavior
What actually happens.

## Environment
- Python version: 3.8
- OS: Windows/Linux/Mac
- Library versions: (output of `pip list`)

## Screenshots/Logs
Include relevant output or error messages.
```

## ✨ Feature Suggestions

Have an idea for an improvement? Submit a feature request with:

1. **Clear title** - Brief description of the feature
2. **Detailed description** - Why this feature would be useful
3. **Example usage** - How the feature would be used
4. **Additional context** - Any other relevant information

## 📚 Documentation

- Update README.md if adding new features
- Add docstrings to all functions and classes
- Update METHODOLOGY.md for algorithm changes
- Add examples in notebooks if applicable

## 🧪 Testing

Before submitting a pull request:
- Test your changes thoroughly
- Run existing code to ensure no breaking changes
- Test edge cases
- Include test results in PR description

## 📞 Questions or Need Help?

- Open a GitHub discussion for questions
- Check existing issues for similar topics
- Comment on related issues

## 📜 Code of Conduct

Be respectful, inclusive, and professional:
- No harassment or discrimination
- Constructive criticism only
- Acknowledge and learn from feedback
- Give credit where due

## 🎓 Learning Resources

- [GitHub's Contribution Guide](https://docs.github.com/en/get-started/quickstart/contributing-to-projects)
- [Git Workflow](https://guides.github.com/introduction/flow/)
- [PEP 8 Style Guide](https://www.python.org/dev/peps/pep-0008/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)

## 📜 License

By contributing to this project, you agree that your contributions will be licensed under the MIT License.

---

**Thank you for contributing to make this project better! 🙌**
