{% set output = [] %}
{% if versiondata.version == "Unreleased" %}
{% set _ = output.append("# Unreleased\n\n## Changes currently on `develop`\n\n") %}
{% else %}
{% set _ = output.append("# v" + versiondata.version + "\n\n*Released " + versiondata.date + "*\n\n") %}
{% endif %}
{% set has_changes = sections.values() | select | list %}
{% if not has_changes %}
{% set _ = output.append("No unreleased changes.\n") %}
{% else %}
{% for section, _ in sections.items() %}
{% for category in definitions %}
{% if category in sections[section] and sections[section][category] %}
{% if versiondata.version == "Unreleased" %}
{% set _ = output.append("### " + definitions[category]["name"] + "\n\n") %}
{% else %}
{% set _ = output.append("## " + definitions[category]["name"] + "\n\n") %}
{% endif %}
{% for text, values in sections[section][category].items() %}
{% set entry = "- " + (text | replace("\n", "\n  ")) %}
{% if values %}
{% set entry = entry + " (" + (values | join(", ")) + ")" %}
{% endif %}
{% set _ = output.append(entry + "\n") %}
{% endfor %}
{% set _ = output.append("\n") %}
{% endif %}
{% endfor %}
{% endfor %}
{% if versiondata.version != "Unreleased" %}
{% set _ = output.append("## Contributors\n") %}
{% endif %}
{% endif %}
{{ output | join("") }}
