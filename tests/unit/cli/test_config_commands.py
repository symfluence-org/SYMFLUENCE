"""Unit tests for config command handlers."""
from __future__ import annotations

import builtins
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from symfluence.cli.commands.config_commands import ConfigCommands
from symfluence.cli.exit_codes import ExitCode

pytestmark = [pytest.mark.unit, pytest.mark.cli, pytest.mark.quick]


class TestConfigListTemplates:
    """Test config list-templates command."""

    @patch('symfluence.resources.list_config_templates')
    def test_list_templates_success(self, mock_list_templates):
        """Test successful template listing."""
        mock_list_templates.return_value = [
            '/path/to/config_template.yaml',
            '/path/to/quickstart_minimal.yaml',
            '/path/to/comprehensive.yaml'
        ]

        args = Namespace(debug=False)

        result = ConfigCommands.list_templates(args)

        assert result == ExitCode.SUCCESS
        mock_list_templates.assert_called_once()

    @patch('symfluence.resources.list_config_templates')
    def test_list_templates_empty(self, mock_list_templates):
        """Test template listing when no templates found."""
        mock_list_templates.return_value = []

        args = Namespace(debug=False)

        result = ConfigCommands.list_templates(args)

        assert result == ExitCode.SUCCESS

    @patch('symfluence.resources.list_config_templates')
    def test_list_templates_import_error(self, mock_list_templates):
        """Test template listing with import error."""
        mock_list_templates.side_effect = ImportError("Cannot import resources")

        args = Namespace(debug=False)

        result = ConfigCommands.list_templates(args)

        assert result == ExitCode.DEPENDENCY_ERROR


class TestConfigUpdate:
    """Test config update command."""

    def test_update_file_not_found(self):
        """Test update with nonexistent file."""
        args = Namespace(
            config_file='/nonexistent/config.yaml',
            interactive=False,
            debug=False
        )

        result = ConfigCommands.update(args)

        assert result == ExitCode.FILE_NOT_FOUND

    def test_update_not_implemented(self, tmp_path):
        """Test config update returns USAGE_ERROR (not implemented)."""
        config_file = tmp_path / 'config.yaml'
        config_file.write_text("DOMAIN_NAME: test")

        args = Namespace(
            config_file=str(config_file),
            interactive=False,
            debug=False
        )

        result = ConfigCommands.update(args)

        # Update feature is not implemented, returns USAGE_ERROR with guidance
        assert result == ExitCode.USAGE_ERROR

    def test_update_interactive_not_implemented(self, tmp_path):
        """Test interactive update returns USAGE_ERROR (not implemented)."""
        config_file = tmp_path / 'config.yaml'
        config_file.write_text("DOMAIN_NAME: test")

        args = Namespace(
            config_file=str(config_file),
            interactive=True,
            debug=False
        )

        result = ConfigCommands.update(args)

        # Update feature is not implemented, returns USAGE_ERROR with guidance
        assert result == ExitCode.USAGE_ERROR


class TestConfigValidate:
    """Test config validate command."""

    @patch('symfluence.SYMFLUENCE')
    @patch('symfluence.cli.commands.base.BaseCommand.load_typed_config')
    def test_validate_success(self, mock_load_config, mock_symfluence_class, tmp_path):
        """Test successful config validation."""
        config_file = tmp_path / 'config.yaml'
        config_file.write_text("DOMAIN_NAME: test")

        mock_load_config.return_value = MagicMock()
        mock_symfluence_class.return_value = MagicMock()

        args = Namespace(
            config=str(config_file),
            debug=False
        )

        result = ConfigCommands.validate(args)

        assert result == ExitCode.SUCCESS

    @patch('symfluence.cli.commands.base.BaseCommand.load_typed_config')
    def test_validate_invalid_yaml(self, mock_load_config):
        """Test validation with invalid YAML."""
        mock_load_config.return_value = None

        args = Namespace(
            config='/some/config.yaml',
            debug=False
        )

        result = ConfigCommands.validate(args)

        assert result == ExitCode.CONFIG_ERROR

    @patch('symfluence.SYMFLUENCE')
    @patch('symfluence.cli.commands.base.BaseCommand.load_typed_config')
    def test_validate_structure_error(self, mock_load_config, mock_symfluence_class, tmp_path):
        """Test validation with structure error."""
        from symfluence.core.exceptions import ConfigurationError

        config_file = tmp_path / 'config.yaml'
        config_file.write_text("DOMAIN_NAME: test")

        mock_load_config.return_value = MagicMock()
        mock_symfluence_class.side_effect = ConfigurationError("Missing required field")

        args = Namespace(
            config=str(config_file),
            debug=False
        )

        result = ConfigCommands.validate(args)

        assert result == ExitCode.CONFIG_ERROR


class TestConfigValidateEnv:
    """Test config validate-env command."""

    def test_validate_env_success(self):
        """Test successful environment validation."""
        args = Namespace(debug=False)

        # This should succeed since required packages are installed in test env
        result = ConfigCommands.validate_env(args)

        # Result depends on installed packages, but shouldn't raise
        assert result in (ExitCode.SUCCESS, ExitCode.DEPENDENCY_ERROR)

    @patch('symfluence.cli.commands.base.BaseCommand._console')
    def test_validate_env_missing_packages(self, mock_console):
        """A package that cannot be imported is reported and fails the check."""
        real_import = builtins.__import__

        # Block only this package. Returning a mock for the other imports leaks: Python 3.12+
        # imports a helper for runtime protocols on first use and keeps it, so a mocked one
        # makes every later isinstance() check against a protocol in this process succeed.
        def import_without_geopandas(name, *args, **kwargs):
            if name == 'geopandas':
                raise ImportError(f"No module named '{name}'")
            return real_import(name, *args, **kwargs)

        with patch('builtins.__import__', side_effect=import_without_geopandas):
            result = ConfigCommands.validate_env(Namespace(debug=False))

        assert result == ExitCode.DEPENDENCY_ERROR
        mock_console.error.assert_called_with('Missing packages: geopandas')


class TestConfigResolve:
    """Test config resolve command."""

    def _make_args(self, config='/some/config.yaml', flat=False, as_json=False,
                   diff=False, section=None, debug=False):
        return Namespace(
            config=config, flat=flat, as_json=as_json,
            diff=diff, section=section, debug=debug
        )

    @patch('symfluence.cli.commands.base.BaseCommand.load_typed_config')
    def test_resolve_success(self, mock_load_config, capsys):
        """Test successful config resolve with default (nested YAML) output."""
        mock_config = MagicMock()
        mock_config.to_dict.return_value = {
            'domain': {'name': 'test_basin'},
            'model': {'hydrological_model': 'SUMMA'}
        }
        mock_load_config.return_value = mock_config

        result = ConfigCommands.resolve(self._make_args())

        assert result == ExitCode.SUCCESS
        captured = capsys.readouterr()
        assert 'test_basin' in captured.out
        assert 'SUMMA' in captured.out
        mock_config.to_dict.assert_called_with(flatten=False)

    @patch('symfluence.cli.commands.base.BaseCommand.load_typed_config')
    def test_resolve_flat_format(self, mock_load_config, capsys):
        """Test resolve with --flat flag outputs uppercase keys."""
        mock_config = MagicMock()
        mock_config.to_dict.return_value = {
            'DOMAIN_NAME': 'test_basin',
            'HYDROLOGICAL_MODEL': 'SUMMA'
        }
        mock_load_config.return_value = mock_config

        result = ConfigCommands.resolve(self._make_args(flat=True))

        assert result == ExitCode.SUCCESS
        captured = capsys.readouterr()
        assert 'DOMAIN_NAME' in captured.out
        assert 'test_basin' in captured.out
        mock_config.to_dict.assert_called_with(flatten=True)

    @patch('symfluence.cli.commands.base.BaseCommand.load_typed_config')
    def test_resolve_json_format(self, mock_load_config, capsys):
        """Test resolve with --json flag outputs valid JSON."""
        import json

        mock_config = MagicMock()
        mock_config.to_dict.return_value = {
            'domain': {'name': 'test_basin'}
        }
        mock_load_config.return_value = mock_config

        result = ConfigCommands.resolve(self._make_args(as_json=True))

        assert result == ExitCode.SUCCESS
        captured = capsys.readouterr()
        parsed = json.loads(captured.out)
        assert parsed['domain']['name'] == 'test_basin'

    @patch('symfluence.core.config.transformers.transform_flat_to_nested')
    @patch('symfluence.core.config.models.SymfluenceConfig')
    @patch('symfluence.cli.commands.base.BaseCommand.load_typed_config')
    def test_resolve_diff_mode(self, mock_load_config, mock_config_cls, mock_transform, capsys):
        """Test resolve with --diff shows only non-default values."""
        mock_config = MagicMock()
        mock_config.domain.name = 'my_custom'
        mock_config.domain.time_start = '2020-01-01 00:00'
        mock_config.domain.time_end = '2020-12-31 23:00'
        mock_config.model.hydrological_model = 'SUMMA'
        mock_config.forcing.dataset = 'ERA5'
        mock_config.system.data_dir = '/data'
        mock_config.system.code_dir = '/code'
        # Nested output for the default (non-flat) path
        mock_config.to_dict.side_effect = lambda flatten: (
            {'DOMAIN_NAME': 'my_custom', 'NUM_PROCESSES': 1}
            if flatten else {'domain': {'name': 'my_custom'}}
        )
        mock_load_config.return_value = mock_config

        # Mock the reference config built by from_minimal
        mock_ref_config = MagicMock()
        mock_ref_config.to_dict.return_value = {
            'DOMAIN_NAME': 'my_custom',  # same → filtered out
            'NUM_PROCESSES': 1  # same → filtered out
        }
        mock_config_cls.from_minimal.return_value = mock_ref_config
        mock_transform.return_value = {'domain': {'name': 'my_custom'}}

        result = ConfigCommands.resolve(self._make_args(diff=True))

        assert result == ExitCode.SUCCESS
        # With ref matching resolved, both keys are same → empty changed set
        mock_transform.assert_called_once()
        call_args = mock_transform.call_args[0][0]
        # Both DOMAIN_NAME and NUM_PROCESSES have same values → filtered out
        assert 'NUM_PROCESSES' not in call_args

    @patch('symfluence.cli.commands.base.BaseCommand.load_typed_config')
    def test_resolve_section_filter(self, mock_load_config, capsys):
        """Test resolve with --section filters to a single section."""
        mock_config = MagicMock()
        mock_config.to_dict.return_value = {
            'domain': {'name': 'test_basin', 'definition_method': 'lumped'},
            'model': {'hydrological_model': 'SUMMA'},
            'system': {'num_processes': 1}
        }
        mock_load_config.return_value = mock_config

        result = ConfigCommands.resolve(self._make_args(section='domain'))

        assert result == ExitCode.SUCCESS
        captured = capsys.readouterr()
        assert 'test_basin' in captured.out
        # Other sections should not appear
        assert 'SUMMA' not in captured.out
        assert 'num_processes' not in captured.out

    @patch('symfluence.cli.commands.base.BaseCommand.load_typed_config')
    def test_resolve_invalid_config(self, mock_load_config):
        """Test resolve with invalid config returns CONFIG_ERROR."""
        mock_load_config.return_value = None

        result = ConfigCommands.resolve(self._make_args())

        assert result == ExitCode.CONFIG_ERROR

    def test_resolve_section_with_flat_error(self):
        """Test --section combined with --flat returns USAGE_ERROR."""
        result = ConfigCommands.resolve(
            self._make_args(flat=True, section='domain')
        )

        assert result == ExitCode.USAGE_ERROR
