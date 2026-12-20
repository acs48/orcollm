// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package dashboard

import (
	"context"
	"fmt"
	"image/color"
	"strconv"
	"strings"
	"time"

	"fyne.io/fyne/v2"
	"fyne.io/fyne/v2/theme"
	"github.com/acs48/wesktop/dashboards"
)

// ---- HELPER: parseColor ----

func parseColor(s string, fallback color.Color) color.Color {
	if s == "" {
		return fallback
	}

	// Named colors
	lower := strings.ToLower(s)
	switch lower {
	case "red", "magenta":
		return color.NRGBA{R: 255, G: 0, B: 0, A: 255}
	case "green":
		return color.NRGBA{R: 0, G: 255, B: 0, A: 255}
	case "blue":
		return color.NRGBA{R: 0, G: 0, B: 255, A: 255}
	case "yellow":
		return color.NRGBA{R: 255, G: 255, B: 0, A: 255}
	case "orange":
		return color.NRGBA{R: 255, G: 165, B: 0, A: 255}
	case "purple":
		return color.NRGBA{R: 128, G: 0, B: 128, A: 255}
	case "cyan":
		return color.NRGBA{R: 0, G: 255, B: 255, A: 255}
	case "white":
		return color.NRGBA{R: 255, G: 255, B: 255, A: 255}
	case "black":
		return color.NRGBA{R: 0, G: 0, B: 0, A: 255}
	case "gray", "grey":
		return color.NRGBA{R: 128, G: 128, B: 128, A: 255}
	}

	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "#")
	s = strings.ReplaceAll(s, "-", "")

	switch len(s) {
	case 3:
		s = string([]byte{s[0], s[0], s[1], s[1], s[2], s[2]})
	case 6:
		r, _ := strconv.ParseInt(s[0:2], 16, 32)
		g, _ := strconv.ParseInt(s[2:4], 16, 32)
		b, _ := strconv.ParseInt(s[4:6], 16, 32)
		return color.NRGBA{R: byte(r), G: byte(g), B: byte(b), A: 255}
	case 8:
		r, _ := strconv.ParseInt(s[0:2], 16, 32)
		g, _ := strconv.ParseInt(s[2:4], 16, 32)
		b, _ := strconv.ParseInt(s[4:6], 16, 32)
		a, _ := strconv.ParseInt(s[6:8], 16, 32)
		return color.NRGBA{R: byte(r), G: byte(g), B: byte(b), A: byte(a)}
	}

	// rgb(r, g, b)
	if strings.HasPrefix(s, "rgb(") && strings.HasSuffix(s, ")") {
		parts := strings.Split(s[4:len(s)-1], ",")
		if len(parts) == 3 {
			r, _ := strconv.Atoi(strings.TrimSpace(parts[0]))
			g, _ := strconv.Atoi(strings.TrimSpace(parts[1]))
			b, _ := strconv.Atoi(strings.TrimSpace(parts[2]))
			return color.NRGBA{R: byte(r), G: byte(g), B: byte(b), A: 255}
		}
	}

	return fallback
}

// ---- HELPER: parseStringArray ----

func parseStringArray(s string) []string {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}

	if strings.HasPrefix(s, "[") && strings.HasSuffix(s, "]") {
		s = s[1 : len(s)-1]
	}

	parts := strings.Split(s, ",")
	var result []string
	for _, p := range parts {
		p = strings.TrimSpace(p)
		p = strings.Trim(p, "\"'")
		if p != "" {
			result = append(result, p)
		}
	}
	return result
}

// ---- HELPER: parseFloatArray ----

func parseFloatArray(s string) []float64 {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}

	if strings.HasPrefix(s, "[") && strings.HasSuffix(s, "]") {
		s = s[1 : len(s)-1]
	}

	parts := strings.Split(s, ",")
	var result []float64
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		v, err := strconv.ParseFloat(p, 64)
		if err == nil {
			result = append(result, v)
		}
	}
	return result
}

// ---- HELPER: getFloat ----

func getFloat(args map[string]any, key string, defaultVal float64) float64 {
	if v, ok := args[key]; ok {
		switch t := v.(type) {
		case float64:
			return t
		case string:
			if val, err := strconv.ParseFloat(t, 64); err == nil {
				return val
			}
		}
	}
	return defaultVal
}

// ---- HELPER: widgetID ----

func widgetID(prefix string) string {
	return fmt.Sprintf("%s_%d", prefix, time.Now().UnixNano())
}

// =============================================================================
// KPI CARD - COMPLETE API
// =============================================================================

func GetCreateKPICardHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "KPI"
		}

		value := getFloat(args, "value", 0)

		card := dashboards.NewKPICard(title, value)

		// Unit: optional suffix (e.g. "$", "%", "ms")
		if unit, ok := args["unit"].(string); ok && unit != "" {
			card.SetValueUnit(unit)
		}

		// Value format: optional Go-style format verb (e.g. "%.2f", "%.0f")
		if vf, ok := args["value_format"].(string); ok && vf != "" {
			card.SetValueFormat(vf)
		}

		// Delta + trend: optional change indicator with direction arrow
		if _, ok := args["delta"]; ok {
			delta := getFloat(args, "delta", 0)
			trend := "neutral"
			if tr, ok := args["trend"].(string); ok {
				trend = strings.ToLower(strings.TrimSpace(tr))
			}
			var kpTrend dashboards.KPITrend
			switch trend {
			case "up":
				kpTrend = dashboards.KPITrendUp
			case "down":
				kpTrend = dashboards.KPITrendDown
			default:
				kpTrend = dashboards.KPITrendNeutral
			}
			card.SetDelta(delta, kpTrend)

			// Delta type: "absolute" (default) or "percentage"
			if dt, ok := args["delta_type"].(string); ok && strings.ToLower(strings.TrimSpace(dt)) == "percentage" {
				card.SetDeltaType(dashboards.DeltaTypePercentage)
			}
		}

		// Sparkline data: optional comma-separated values for mini trend chart
		if sd, ok := args["sparkline_data"].(string); ok && sd != "" {
			data := parseFloatArray(sd)
			if len(data) > 0 {
				card.SetSparklineData(data)
			}
		} else if sdArr, ok := args["sparkline_data"].([]any); ok {
			var data []float64
			for _, item := range sdArr {
				if f, ok := item.(float64); ok {
					data = append(data, f)
				}
			}
			if len(data) > 0 {
				card.SetSparklineData(data)
			}
		}

		id := widgetID("kpi")
		fyne.Do(func() {
			renderer(card)
		})

		return WidgetResult{
			WidgetID: id,
			Type:     "kpi_card",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func GetCreateKPICardParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Label displayed at the top of the card (e.g. 'Revenue', 'Active Users', 'Conversion Rate')",
		},
		"value": map[string]any{
			"type":        "number",
			"required":    true,
			"description": "The primary metric value to display prominently (e.g. 124500, 87.3)",
		},
		"unit": map[string]any{
			"type":        "string",
			"description": "Unit suffix shown after the value (e.g. '$', '%', 'ms', 'kg'). Default: none",
		},
		"value_format": map[string]any{
			"type":        "string",
			"description": "Go-style numeric format verb for the value display (e.g. '%.2f' for 2 decimals, '%.0f' for no decimals). Default: auto",
		},
		"delta": map[string]any{
			"type":        "number",
			"description": "Change value shown with a trend arrow below the main value. Positive = improvement. Example: 12.5",
		},
		"trend": map[string]any{
			"type":        "string",
			"description": "Direction of the delta change: 'up' (improving/increasing), 'down' (declining), or 'neutral' (no direction). Default: 'neutral'",
		},
		"delta_type": map[string]any{
			"type":        "string",
			"description": "How the delta is interpreted: 'absolute' (raw difference, default) or 'percentage' (shows as %, e.g. '12.5%'). Default: 'absolute'",
		},
		"sparkline_data": map[string]any{
			"type":        "string",
			"description": "Comma-separated numeric values for a mini sparkline trend chart at the bottom of the card. Example: '80,85,78,92,95,88,102,110'",
		},
	}
}

func GetCreateKPICardDescription() string {
	return "Create a KPI summary card that prominently displays a single metric value with a label, optional unit, and optional trend indicator (delta with up/down arrow). A mini sparkline chart can be added at the bottom to show historical data points. Use this for key dashboard metrics like revenue, active users, conversion rate, order count, or any single-number summary. Requires title and value. Optionally configure unit, value format, delta (change amount), trend direction (up/down/neutral), delta type (absolute or percentage), and sparkline data (comma-separated historical values)."
}

// =============================================================================
// BAR GRAPH - COMPLETE API
// =============================================================================

func GetCreateBarGraphHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "Bar Chart"
		}

		orientation := dashboards.BarOrientationVertical
		if o, ok := args["orientation"].(string); ok && strings.ToLower(o) == "horizontal" {
			orientation = dashboards.BarOrientationHorizontal
		}

		graph := dashboards.NewBarGraph(title, orientation)

		// Scale max (optional, default auto=0)
		if sm, ok := args["scale_max"]; ok {
			switch t := sm.(type) {
			case float64:
				graph.SetScaleMax(t)
			case string:
				if v, err := strconv.ParseFloat(t, 64); err == nil {
					graph.SetScaleMax(v)
				}
			}
		}

		// Entries: required - format "label:value:color;label:value:color"
		if entries, ok := args["entries"].(string); ok && entries != "" {
			pairs := strings.Split(entries, ";")
			entriesList := make([]dashboards.BarEntry, 0, len(pairs))
			for _, pair := range pairs {
				parts := strings.SplitN(strings.TrimSpace(pair), ":", 3)
				if len(parts) >= 2 {
					val, _ := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
					entry := dashboards.BarEntry{
						Label: strings.TrimSpace(parts[0]),
						Value: val,
					}
					if len(parts) == 3 && strings.TrimSpace(parts[2]) != "" {
						entry.Color = parseColor(strings.TrimSpace(parts[2]), theme.Color(theme.ColorNamePrimary))
					}
					entriesList = append(entriesList, entry)
				}
			}
			graph.SetEntries(entriesList)
		}

		id := widgetID("bargraph")
		fyne.Do(
			func() {
				renderer(graph)
			},
		)

		return WidgetResult{
			WidgetID: id,
			Type:     "bargraph",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func GetCreateBarGraphParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Title displayed above the bar chart (e.g. 'Sales by Month', 'Regional Revenue')",
		},
		"entries": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Semicolon-separated bar entries. Format: 'label:value:color;label:value:color' where color is optional and can be a named color (blue, green, red, orange, purple, yellow, cyan) or hex (#4682B4). If color is omitted, the default theme color is used. Example: 'Jan:20:blue;Feb:40:blue;Mar:60:blue;Apr:30:blue'",
		},
		"orientation": map[string]any{
			"type":        "string",
			"description": "Bar orientation: 'vertical' (default) or 'horizontal'. Vertical bars grow upward, horizontal bars grow rightward.",
		},
		"scale_max": map[string]any{
			"type":        "number",
			"description": "Maximum value of the Y-axis scale. If omitted or 0, the scale is automatically calculated from the highest bar value.",
		},
	}
}

func GetCreateBarGraphDescription() string {
	return "Create a bar chart for comparing values across discrete categories. Each bar represents a category with a label and numeric value, and optionally a custom color. Use this for visualizing comparisons like monthly sales, regional performance, quarterly results, or any categorical data. Supports both vertical and horizontal orientations. Entries use a simple format: 'label:value:color;label:value:color' with named colors or hex values. Requires title and entries. Optionally configure orientation and scale maximum."
}

// =============================================================================
// DONUT CHART - COMPLETE API
// =============================================================================

func GetCreateDonutChartHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "Donut Chart"
		}

		chart := dashboards.NewDonutChart(title)

		// Stroke width (optional)
		if sw, ok := args["stroke_width"]; ok {
			switch t := sw.(type) {
			case float64:
				chart.SetStrokeWidth(float32(t))
			case string:
				if v, err := strconv.ParseFloat(t, 32); err == nil {
					chart.SetStrokeWidth(float32(v))
				}
			}
		}

		// Show legend (optional, default true)
		if v, ok := args["show_legend"]; ok {
			if b, ok := v.(bool); ok {
				chart.SetShowLegend(b)
			}
		}

		// Show values (optional, default true)
		if v, ok := args["show_values"]; ok {
			if b, ok := v.(bool); ok {
				chart.SetShowValues(b)
			}
		}

		// Segments: required - format "label:value:color;label:value:color"
		if segments, ok := args["segments"].(string); ok && segments != "" {
			pairs := strings.Split(segments, ";")
			segList := make([]dashboards.DonutSegment, 0, len(pairs))
			for _, pair := range pairs {
				parts := strings.SplitN(strings.TrimSpace(pair), ":", 3)
				if len(parts) >= 2 {
					val, _ := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
					seg := dashboards.DonutSegment{
						Label: strings.TrimSpace(parts[0]),
						Value: val,
					}
					if len(parts) == 3 && strings.TrimSpace(parts[2]) != "" {
						seg.Color = parseColor(strings.TrimSpace(parts[2]), theme.Color(theme.ColorNamePrimary))
					}
					segList = append(segList, seg)
				}
			}
			chart.SetSegments(segList)
		}

		id := widgetID("donut")
		fyne.Do(
			func() {
				renderer(chart)
			},
		)

		return WidgetResult{
			WidgetID: id,
			Type:     "donut_chart",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func GetCreateDonutChartParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Title displayed above the donut chart (e.g. 'Traffic Sources', 'Budget Allocation')",
		},
		"segments": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Semicolon-separated segment definitions. Format: 'label:value:color;label:value:color' where color is optional and can be a named color (blue, green, red, orange, purple, yellow, cyan) or hex (#4682B4). If color is omitted, the default theme color is used. Example: 'Direct:35:blue;Organic:28:green;Referral:18:orange;Social:12:red'",
		},
		"stroke_width": map[string]any{
			"type":        "number",
			"description": "Thickness of the donut ring in pixels (e.g. 24). Default: 30",
		},
		"show_legend": map[string]any{
			"type":        "boolean",
			"description": "Whether to display a legend with segment labels. Default: true",
		},
		"show_values": map[string]any{
			"type":        "boolean",
			"description": "Whether to display numeric values on each segment. Default: true",
		},
	}
}

func GetCreateDonutChartDescription() string {
	return "Create a donut/ring chart showing proportional segments of a whole. Each segment has a label, a numeric value, and an optional color. Use this for visualizing distributions like traffic sources, budget allocation, market share, or any part-to-whole relationship. Segments use a simple format: 'label:value:color;label:value:color' with named colors (blue, green, red, orange, purple, yellow, cyan) or hex values. Requires title and segments. Optionally configure ring thickness, legend visibility, and value labels."
}

// =============================================================================
// CIRCULAR PROGRESS - COMPLETE API
// =============================================================================

func GetCreateCircularProgressHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		minVal := getFloat(args, "min", 0)
		maxVal := getFloat(args, "max", 100)
		value := getFloat(args, "value", 0)

		title, _ := args["title"].(string)

		progress := dashboards.NewCircularProgress(minVal, maxVal, value)

		if title != "" {
			progress.SetTitle(title)
		}
		if unit, ok := args["unit"].(string); ok && unit != "" {
			progress.SetUnit(unit)
		}
		if rc, ok := args["ring_color"].(string); ok && rc != "" {
			progress.SetRingColor(parseColor(rc, theme.Color(theme.ColorNamePrimary)))
		}

		progress.SetStrokeWidth(12.) // hardcoded - not to put too much on orcollm.

		if v, ok := args["show_percentage"]; ok {
			if b, ok := v.(bool); ok {
				progress.SetShowPercentage(b)
			}
		}

		id := widgetID("circular")
		fyne.Do(
			func() {
				renderer(progress)
			},
		)

		return WidgetResult{
			WidgetID: id,
			Type:     "circular_progress",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func GetCreateCircularProgressParameters() map[string]any {
	return map[string]any{
		"title":           map[string]any{"type": "string", "description": "Label shown above the gauge (e.g. 'CPU', 'Memory')"},
		"min":             map[string]any{"type": "number", "required": true, "description": "Minimum value of the gauge range (e.g. 0)"},
		"max":             map[string]any{"type": "number", "required": true, "description": "Maximum value of the gauge range (e.g. 100)"},
		"value":           map[string]any{"type": "number", "required": true, "description": "Current value to display, must be between min and max"},
		"show_percentage": map[string]any{"type": "boolean", "description": "Whether to display the percentage value inside the gauge"},
		"unit":            map[string]any{"type": "string", "description": "Unit suffix shown with the percentage (e.g. '%', 'ms', '°C')"},
		"ring_color":      map[string]any{"type": "string", "description": "Hex or named color for the filled progress ring (e.g. '#32B4DC' or 'blue')"},
	}
}

func GetCreateCircularProgressDescription() string {
	return "Create a circular progress gauge showing a single value within a min-max range. The filled ring visually represents how close the value is to the maximum. Use this for metrics like CPU usage, battery level, or any bounded scalar value. Requires min, max, and value parameters. Optionally configure title, unit, ring color, and whether to show the value label."
}

// =============================================================================
// TACHOMETER - COMPLETE API
// =============================================================================

func GetCreateTachometerHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "Gauge"
		}

		minVal := getFloat(args, "min", 0)
		maxVal := getFloat(args, "max", 100)
		value := getFloat(args, "value", 0)

		tacho := dashboards.NewTachometer(title, minVal, maxVal, value)
		tacho.SetShowTicks(false)

		if unit, ok := args["unit"].(string); ok && unit != "" {
			tacho.SetUnit(unit)
		}
		if nc, ok := args["needle_color"].(string); ok && nc != "" {
			tacho.SetNeedleColor(parseColor(nc, color.NRGBA{R: 220, G: 50, B: 50, A: 255}))
		}

		// Zones: support string format "start:end:color;start:end:color" or array format
		// If not provided, auto-generate a default 3-zone scheme (green/yellow/red)
		if zones, ok := args["zones"]; ok {
			if zonesStr, ok := zones.(string); ok && zonesStr != "" {
				// "start:end:color;start:end:color"
				parts := strings.Split(zonesStr, ";")
				for _, part := range parts {
					fields := strings.SplitN(part, ":", 3)
					if len(fields) == 3 {
						s, _ := strconv.ParseFloat(strings.TrimSpace(fields[0]), 64)
						e, _ := strconv.ParseFloat(strings.TrimSpace(fields[1]), 64)
						tacho.AddZone(s, e, parseColor(strings.TrimSpace(fields[2]), theme.Color(theme.ColorNamePrimary)))
					}
				}
			} else if zonesArr, ok := zones.([]any); ok {
				for _, item := range zonesArr {
					if m, ok := item.(map[string]any); ok {
						s := getFloatFromMap(m, "start", 0)
						e := getFloatFromMap(m, "end", 0)
						c := theme.Color(theme.ColorNamePrimary)
						if cl, ok := m["color"].(string); ok && cl != "" {
							c = parseColor(cl, c)
						}
						tacho.AddZone(s, e, c)
					}
				}
			}
		} else {
			// Auto-generate default 3-zone scheme: green (0-66%), yellow (66-83%), red (83-100%)
			rangeSize := maxVal - minVal
			zone1End := minVal + rangeSize*0.66
			zone2End := minVal + rangeSize*0.83
			tacho.AddZone(minVal, zone1End, color.NRGBA{R: 50, G: 200, B: 50, A: 255})   // green
			tacho.AddZone(zone1End, zone2End, color.NRGBA{R: 255, G: 200, B: 0, A: 255}) // yellow
			tacho.AddZone(zone2End, maxVal, color.NRGBA{R: 220, G: 50, B: 50, A: 255})   // red
		}

		id := widgetID("tachometer")
		fyne.Do(
			func() {
				renderer(tacho)
			},
		)

		return WidgetResult{
			WidgetID: id,
			Type:     "tachometer",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func getFloatFromMap(m map[string]any, key string, defaultVal float64) float64 {
	if v, ok := m[key]; ok {
		if f, ok := v.(float64); ok {
			return f
		}
	}
	return defaultVal
}

func GetCreateTachometerParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Label shown above the gauge (e.g. 'Speed', 'Temperature', 'Pressure')",
		},
		"min": map[string]any{
			"type":        "number",
			"required":    true,
			"description": "Minimum value of the gauge scale (e.g. 0)",
		},
		"max": map[string]any{
			"type":        "number",
			"required":    true,
			"description": "Maximum value of the gauge scale (e.g. 240)",
		},
		"value": map[string]any{
			"type":        "number",
			"required":    true,
			"description": "Current needle value, must be between min and max (e.g. 120)",
		},
		"zones": map[string]any{
			"type":        "string",
			"description": "Optional semicolon-separated zone definitions for the gauge arc. Format: 'start:end:color;start:end:color' where color can be a named color (green, yellow, red, orange) or hex (#32C832). Example: '0:120:green;120:180:yellow;180:240:red'. If omitted, default zones are auto-generated: green (0-66%), yellow (66-83%), red (83-100%).",
		},
		"unit": map[string]any{
			"type":        "string",
			"description": "Unit suffix shown with the value (e.g. ' km/h', ' °C', ' bar')",
		},
		"needle_color": map[string]any{
			"type":        "string",
			"description": "Hex color for the needle pointer (e.g. '#DC3232'). Default: red",
		},
	}
}

func GetCreateTachometerDescription() string {
	return "Create a semi-circular speedometer-style gauge with a needle pointing to the current value on a colored arc scale. The gauge is divided into colored zones (e.g. green for safe, yellow for warning, red for danger) that provide at-a-glance visual feedback. Use this for displaying instrument readings like speed, temperature, pressure, CPU load, or any scalar measurement. Requires title, min, max, and value. Zones are optional - if omitted, default zones are auto-generated (green 0-66%, yellow 66-83%, red 83-100%). To customize zones, use the simple format 'start:end:color;start:end:color' with named colors (green, yellow, red, orange) or hex values. Optionally configure unit label and needle color."
}

// =============================================================================
// HISTOGRAM - COMPLETE API
// =============================================================================

func GetCreateHistogramHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "Histogram"
		}

		// Data: required - raw data values (the histogram auto-bins them)
		var data []float64
		if dataStr, ok := args["data"].(string); ok && dataStr != "" {
			data = parseFloatArray(dataStr)
		} else if dataArr, ok := args["data"].([]any); ok {
			for _, item := range dataArr {
				if f, ok := item.(float64); ok {
					data = append(data, f)
				}
			}
		}

		// Bin count: required
		binCount := int(getFloat(args, "bin_count", 10))

		hist := dashboards.NewHistogram(title, data)
		hist.SetBinCount(binCount)

		if v, ok := args["show_labels"]; ok {
			if b, ok := v.(bool); ok {
				hist.SetShowLabels(b)
			}
		}
		if v, ok := args["show_grid"]; ok {
			if b, ok := v.(bool); ok {
				hist.SetShowGrid(b)
			}
		}
		if v, ok := args["show_values"]; ok {
			if b, ok := v.(bool); ok {
				hist.SetShowValues(b)
			}
		}
		if v, ok := args["show_normal"]; ok {
			if b, ok := v.(bool); ok {
				hist.SetShowNormal(b)
			}
		}

		id := widgetID("histogram")
		fyne.Do(func() {
			renderer(hist)
		})

		return WidgetResult{
			WidgetID: id,
			Type:     "histogram",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func GetCreateHistogramParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Title displayed above the histogram (e.g. 'Response Times', 'Test Scores')",
		},
		"data": map[string]any{
			"type":        "array",
			"required":    true,
			"description": "Array of raw numeric data values. The histogram automatically bins these values. Example: [23, 45, 67, 12, 89, 34, 56, 78]",
			"items": map[string]any{
				"type": "number",
			},
		},
		"bin_count": map[string]any{
			"type":        "number",
			"required":    true,
			"description": "Number of bins/bars to divide the data into (e.g. 10). The widget auto-calculates bin boundaries from the data range.",
		},
		"show_labels": map[string]any{
			"type":        "boolean",
			"description": "Whether to display bin range labels on the X-axis (e.g. '0-10', '10-20'). Default: true",
		},
		"show_grid": map[string]any{
			"type":        "boolean",
			"description": "Whether to display horizontal grid lines. Default: true",
		},
		"show_values": map[string]any{
			"type":        "boolean",
			"description": "Whether to display the count/value on top of each bar. Default: true",
		},
		"show_normal": map[string]any{
			"type":        "boolean",
			"description": "Whether to overlay a normal distribution curve on the histogram. Default: true",
		},
	}
}

func GetCreateHistogramDescription() string {
	return "Create a histogram chart showing the frequency distribution of raw data values. Provide the raw data as an array of numbers and specify how many bins to use—the widget automatically calculates bin boundaries and counts. Use this for visualizing data distributions like test scores, response times, temperatures, or any continuous numeric dataset. Optionally overlay a normal distribution curve and toggle labels, grid lines, and value labels. Requires title, data, and bin_count."
}

// =============================================================================
// RADAR CHART - COMPLETE API
// =============================================================================

func GetCreateRadarChartHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "Radar Chart"
		}

		radar := dashboards.NewRadarChart(title)

		// Axes: required - format "label:min:max;label:max" (min is optional)
		if axes, ok := args["axes"].(string); ok && axes != "" {
			pairs := strings.Split(axes, ";")
			axisList := make([]dashboards.RadarAxis, 0, len(pairs))
			for _, pair := range pairs {
				parts := strings.SplitN(strings.TrimSpace(pair), ":", 3)
				if len(parts) == 3 {
					// "label:min:max"
					minVal, _ := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
					maxVal, _ := strconv.ParseFloat(strings.TrimSpace(parts[2]), 64)
					axisList = append(axisList, dashboards.RadarAxis{
						Label: strings.TrimSpace(parts[0]),
						Min:   minVal,
						Max:   maxVal,
					})
				} else if len(parts) == 2 {
					// "label:max"
					maxVal, _ := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
					axisList = append(axisList, dashboards.RadarAxis{
						Label: strings.TrimSpace(parts[0]),
						Max:   maxVal,
					})
				} else if len(parts) == 1 {
					// "label" only
					axisList = append(axisList, dashboards.RadarAxis{
						Label: strings.TrimSpace(parts[0]),
						Max:   100,
					})
				}
			}
			radar.SetAxes(axisList)
		}

		// Series: required - format "name:v1,v2,v3:color;name2:v1,v2,v3:color2"
		if series, ok := args["series"].(string); ok && series != "" {
			parts := strings.Split(series, ";")
			serList := make([]dashboards.RadarSeries, 0, len(parts))
			for _, part := range parts {
				pv := strings.SplitN(strings.TrimSpace(part), ":", 3)
				if len(pv) >= 2 {
					vals := parseFloatArray(pv[1])
					ser := dashboards.RadarSeries{
						Name:    strings.TrimSpace(pv[0]),
						Values:  vals,
						Opacity: 0.0, // no fill
					}
					serList = append(serList, ser)
				}
			}
			radar.SetSeries(serList)
		}

		radar.SetShowValues(true)

		id := widgetID("radar")
		fyne.Do(func() {
			renderer(radar)
		})

		return WidgetResult{
			WidgetID: id,
			Type:     "radar_chart",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func GetCreateRadarChartParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Title displayed above the radar chart (e.g. 'Player Stats', 'Skill Comparison')",
		},
		"axes": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Semicolon-separated axis definitions. Format: 'label:min:max;label:max;label' where min is optional (default 0) and max is optional (default 100). When min is specified, the axis scale starts from min instead of 0, useful for zooming into a narrow range. Example: 'Speed:10:100;Strength:800:1000;Defense:100;Magic;Stamina:100'",
		},
		"series": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Semicolon-separated data series. Format: 'name:v1,v2,v3;name2:v1,v2,v3' with each series having the same number of values as there are axes. Example: 'Player A:85,60,70,40,75;Player B:50,80,55,90,45'",
		},
	}
}

func GetCreateRadarChartDescription() string {
	return "Create a radar/spider chart for comparing multiple data points across the same dimensions. Each axis represents a different dimension (e.g. speed, strength, defense), and each series plots values across all axes forming a polygon. Supports multiple series for direct comparison (e.g. two players, two products). Use this for skill comparisons, product feature analysis, or any multi-dimensional comparison. Axes use format 'label:min:max;label:max;label' where min is optional (default 0) and max is optional (default 100). Specifying min per axis allows zooming into a narrow value range (e.g. 'Temp:80:100' for values between 80-100). Series use format 'name:v1,v2,v3;name2:v1,v2,v3'. Requires title, axes, and series."
}

// =============================================================================
// BULLET GRAPH - COMPLETE API
// =============================================================================

func GetCreateBulletGraphHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "Bullet Graph"
		}

		minVal := getFloat(args, "min", 0)
		maxVal := getFloat(args, "max", 100)
		value := getFloat(args, "value", 50)

		bullet := dashboards.NewBulletGraph(title, minVal, maxVal, value)

		if unit, ok := args["unit"].(string); ok && unit != "" {
			bullet.SetUnit(unit)
		}
		if _, ok := args["target"]; ok {
			bullet.SetTarget(getFloat(args, "target", 0))
		}

		// Zones: support string format "start:end:color;start:end:color"
		if zones, ok := args["zones"]; ok {
			if zonesStr, ok := zones.(string); ok && zonesStr != "" {
				// "start:end:color;start:end:color"
				parts := strings.Split(zonesStr, ";")
				for _, part := range parts {
					fields := strings.SplitN(part, ":", 3)
					if len(fields) == 3 {
						s, _ := strconv.ParseFloat(strings.TrimSpace(fields[0]), 64)
						e, _ := strconv.ParseFloat(strings.TrimSpace(fields[1]), 64)
						bullet.AddZone(s, e, parseColor(strings.TrimSpace(fields[2]), theme.Color(theme.ColorNamePrimary)))
					}
				}
			} else if zonesArr, ok := zones.([]any); ok {
				for _, item := range zonesArr {
					if m, ok := item.(map[string]any); ok {
						s := getFloatFromMap(m, "start", 0)
						e := getFloatFromMap(m, "end", 0)
						c := theme.Color(theme.ColorNamePrimary)
						if cl, ok := m["color"].(string); ok && cl != "" {
							c = parseColor(cl, c)
						}
						bullet.AddZone(s, e, c)
					}
				}
			}
		}

		id := widgetID("bullet")
		fyne.Do(func() {
			renderer(bullet)
		})

		return WidgetResult{
			WidgetID: id,
			Type:     "bullet_graph",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func GetCreateBulletGraphParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Label shown above the bullet graph (e.g. 'Revenue', 'Performance', 'Satisfaction')",
		},
		"min": map[string]any{
			"type":        "number",
			"required":    true,
			"description": "Minimum value of the scale range (e.g. 0)",
		},
		"max": map[string]any{
			"type":        "number",
			"required":    true,
			"description": "Maximum value of the scale range (e.g. 100)",
		},
		"value": map[string]any{
			"type":        "number",
			"required":    true,
			"description": "Current measured value to display, must be between min and max (e.g. 67)",
		},
		"zones": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Semicolon-separated zone definitions for performance bands. Format: 'start:end:color;start:end:color' where color can be a named color (green, yellow, red, orange, gray, purple, cyan, blue, etc.) or hex (#32C832). Example: '0:40:gray;40:70:yellow;70:100:green'",
		},
		"unit": map[string]any{
			"type":        "string",
			"description": "Unit suffix shown with the value (e.g. ' k', '%', ' ms')",
		},
		"target": map[string]any{
			"type":        "number",
			"description": "Target/comparison marker value displayed as a vertical line on the bar (e.g. 80)",
		},
	}
}

func GetCreateBulletGraphDescription() string {
	return "Create a compact horizontal bullet graph for performance measurement. The bar shows a current value against a min-max scale with colored background zones indicating performance levels (e.g. poor=gray, satisfactory=yellow, good=green). An optional target marker line shows the goal. Use this for KPI performance indicators like revenue vs targets, satisfaction scores, or any metric compared against qualitative thresholds. Requires title, min, max, value, and zones. To define zones, use the simple format 'start:end:color;start:end:color' with named colors (green, yellow, red, orange, gray, purple, cyan, blue) or hex values. Optionally configure unit and target marker."
}

// =============================================================================
// SPARK LINE - COMPLETE API
// =============================================================================

func GetCreateSparkLineHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "Trend"
		}

		// Data: required - comma-separated numeric values (or JSON array)
		var data []float64
		if dataStr, ok := args["data"].(string); ok && dataStr != "" {
			data = parseFloatArray(dataStr)
		} else if dataArr, ok := args["data"].([]any); ok {
			for _, item := range dataArr {
				if f, ok := item.(float64); ok {
					data = append(data, f)
				}
			}
		}

		spark := dashboards.NewSparkLine(title, data)

		// Mode: "line" (default) or "area"
		if mode, ok := args["mode"].(string); ok {
			if strings.ToLower(strings.TrimSpace(mode)) == "area" {
				spark.SetMode(dashboards.SparkLineModeSmoothArea)
				if ac, ok := args["area_color"].(string); ok && ac != "" {
					spark.SetAreaColor(parseColor(ac, color.NRGBA{R: 70, G: 130, B: 180, A: 80}))
				}
			} else {
				spark.SetMode(dashboards.SparkLineModeLine)
			}
		}

		// Line color (optional)
		if clr, ok := args["color"].(string); ok && clr != "" {
			spark.SetLineColor(parseColor(clr, theme.Color(theme.ColorNamePrimary)))
		}

		// Visibility toggles
		if v, ok := args["show_points"]; ok {
			if b, ok := v.(bool); ok {
				spark.SetShowPoints(b)
			}
		}
		if v, ok := args["show_grid"]; ok {
			if b, ok := v.(bool); ok {
				spark.SetShowGrid(b)
			}
		}
		if v, ok := args["show_x_labels"]; ok {
			if b, ok := v.(bool); ok {
				spark.SetShowXLabels(b)
			}
		}
		if v, ok := args["show_y_labels"]; ok {
			if b, ok := v.(bool); ok {
				spark.SetShowYLabels(b)
			}
		}
		if v, ok := args["show_minmax"]; ok {
			if b, ok := v.(bool); ok {
				spark.SetShowMinMax(b)
			}
		}

		// Labels: optional comma-separated category labels for X-axis
		if labels, ok := args["labels"].(string); ok && labels != "" {
			spark.SetLabels(parseStringArray(labels))
		}

		id := widgetID("sparkline")
		fyne.Do(func() {
			renderer(spark)
		})

		return WidgetResult{
			WidgetID: id,
			Type:     "sparkline",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func GetCreateSparkLineParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Title displayed above the sparkline chart (e.g. 'Monthly Revenue', 'Temperature Trend')",
		},
		"data": map[string]any{
			"type":        "array",
			"required":    true,
			"description": "Array of numeric values representing the data points to plot. Example: [12, 18, 14, 22, 28, 24, 32, 38, 35, 42, 48, 55]",
			"items": map[string]any{
				"type": "number",
			},
		},
		"mode": map[string]any{
			"type":        "string",
			"description": "Chart rendering mode: 'line' (default, line chart) or 'area' (filled area under the curve).",
		},
		"color": map[string]any{
			"type":        "string",
			"description": "Hex or named color for the line (e.g. '#4682B4' or 'blue'). Default: theme primary color",
		},
		"area_color": map[string]any{
			"type":        "string",
			"description": "Hex or named color for the filled area when mode is 'area' (e.g. '#4682B4' or 'blue'). Default: semi-transparent blue",
		},
		"labels": map[string]any{
			"type":        "string",
			"description": "Comma-separated category labels for the X-axis (e.g. 'Jan,Feb,Mar,Apr,May,Jun'). Must match the number of data points.",
		},
		"show_points": map[string]any{
			"type":        "boolean",
			"description": "Whether to display individual data points as dots on the line. Default: false",
		},
		"show_grid": map[string]any{
			"type":        "boolean",
			"description": "Whether to display horizontal grid lines. Default: false",
		},
		"show_x_labels": map[string]any{
			"type":        "boolean",
			"description": "Whether to display X-axis category labels. Default: false",
		},
		"show_y_labels": map[string]any{
			"type":        "boolean",
			"description": "Whether to display Y-axis numeric labels. Default: false",
		},
		"show_minmax": map[string]any{
			"type":        "boolean",
			"description": "Whether to annotate the minimum and maximum values on the chart. Default: false",
		},
	}
}

func GetCreateSparkLineDescription() string {
	return "Create a sparkline line chart for showing trends over time or across categories. Plots a series of numeric data points connected by a line, with optional area fill mode. Use this for visualizing trends like monthly revenue, temperature changes, stock prices, or any time-series data. Supports optional X-axis labels, data point markers, grid lines, and min/max annotations. Requires title and data (array of numbers). Optionally configure mode (line or area), line color, area color, category labels (comma-separated), and visibility toggles for points, grid, X labels, Y labels, and min/max annotations."
}

// =============================================================================
// GANTT CHART - COMPLETE API
// =============================================================================

func GetCreateGanttChartHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "Gantt Chart"
		}

		gantt := dashboards.NewGanttChart(title)

		// Tasks: required - format "name|start_date|end_date|progress|color;..."
		// Uses pipe separator to avoid conflicts with date/time formats
		// Color is optional; if omitted, the widget uses the default theme color
		if tasks, ok := args["tasks"].(string); ok && tasks != "" {
			parts := strings.Split(tasks, ";")
			taskList := make([]dashboards.GanttTask, 0, len(parts))
			for _, part := range parts {
				fields := strings.SplitN(strings.TrimSpace(part), "|", 5)
				if len(fields) >= 3 {
					var progress float64
					if len(fields) >= 4 {
						progress, _ = strconv.ParseFloat(strings.TrimSpace(fields[3]), 64)
					}

					startDate, startErr := time.Parse("2006-01-02", strings.TrimSpace(fields[1]))
					endDate, endErr := time.Parse("2006-01-02", strings.TrimSpace(fields[2]))

					if startErr != nil || endErr != nil {
						continue // Skip malformed tasks
					}

					task := dashboards.GanttTask{
						Name:     strings.TrimSpace(fields[0]),
						Start:    startDate,
						End:      endDate,
						Progress: progress,
					}
					if len(fields) == 5 && strings.TrimSpace(fields[4]) != "" {
						task.Color = parseColor(strings.TrimSpace(fields[4]), theme.Color(theme.ColorNamePrimary))
					}
					taskList = append(taskList, task)
				}
			}
			gantt.SetTasks(taskList)
		}

		// Row height (optional)
		if rh, ok := args["row_height"]; ok {
			switch t := rh.(type) {
			case float64:
				gantt.SetRowHeight(float32(t))
			case string:
				if v, err := strconv.ParseFloat(t, 32); err == nil {
					gantt.SetRowHeight(float32(v))
				}
			}
		}

		id := widgetID("gantt")
		fyne.Do(func() {
			renderer(gantt)
		})

		return WidgetResult{
			WidgetID: id,
			Type:     "gantt_chart",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func GetCreateGanttChartParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Title displayed above the Gantt chart (e.g. 'Project Timeline', 'Sprint Plan')",
		},
		"tasks": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Semicolon-separated task definitions. Format: 'name|start_date|end_date|progress|color;...' where name is the task label, dates are in YYYY-MM-DD format, progress is a decimal 0-1 (optional, default 0), and color is a named color or hex (optional, e.g. 'green' or '#64B464'). Uses pipe (|) as field separator to avoid conflicts with date formats. The chart auto-detects time granularity (hourly, daily, monthly) from the task spans. Example: 'Requirements|2024-01-01|2024-01-15|1.0:green;Design|2024-01-10|2024-01-25|0.7:blue;Development|2024-01-20|2024-02-28|0.3:orange'",
		},
		"row_height": map[string]any{
			"type":        "number",
			"description": "Height of each task row in pixels (e.g. 36). Default: auto",
		},
	}
}

func GetCreateGanttChartDescription() string {
	return "Create a Gantt chart for project timelines and task scheduling. Each task is displayed as a horizontal bar spanning from start date to end date, with an optional progress fill showing completion percentage and an optional per-task color. The chart automatically detects time granularity (hourly, daily, or monthly) from the task spans—no manual configuration needed. Use this for project planning, sprint tracking, resource scheduling, machinery startup sequences, or any timeline visualization. Tasks use a simple pipe-separated format: 'name|start_date|end_date|progress|color;...' where dates are YYYY-MM-DD, progress is 0-1 (optional), and color is a named color or hex (optional). Requires title and tasks. Optionally configure row height."
}

// =============================================================================
// RANGE RADAR - COMPLETE API
// =============================================================================

func GetCreateRangeRadarHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "Range Radar"
		}

		radar := dashboards.NewRangeRadar(title)

		// Axes: required - format "label:rangemin:rangemax:bandmin:bandmax;..."
		if axes, ok := args["axes"].(string); ok && axes != "" {
			parts := strings.Split(axes, ";")
			axisList := make([]dashboards.RangeRadarAxis, 0, len(parts))
			for _, part := range parts {
				fields := strings.SplitN(part, ":", 5)
				if len(fields) == 5 {
					rMin, _ := strconv.ParseFloat(strings.TrimSpace(fields[1]), 64)
					rMax, _ := strconv.ParseFloat(strings.TrimSpace(fields[2]), 64)
					bMin, _ := strconv.ParseFloat(strings.TrimSpace(fields[3]), 64)
					bMax, _ := strconv.ParseFloat(strings.TrimSpace(fields[4]), 64)
					axisList = append(axisList, dashboards.RangeRadarAxis{
						Label:    strings.TrimSpace(fields[0]),
						RangeMin: rMin,
						RangeMax: rMax,
						BandMin:  bMin,
						BandMax:  bMax,
					})
				}
			}
			radar.SetAxes(axisList)
		}

		// Values: required - comma-separated current readings
		if values, ok := args["values"].(string); ok && values != "" {
			vals := parseFloatArray(values)
			radar.SetStatus(dashboards.RangeRadarStatus{
				Name:   "Current",
				Values: vals,
			})
		}

		// Status color (optional)
		if sc, ok := args["status_color"].(string); ok && sc != "" {
			radar.SetStatus(dashboards.RangeRadarStatus{
				Name:   "Current",
				Values: radar.GetStatus().Values,
				Color:  parseColor(sc, theme.Color(theme.ColorNamePrimary)),
			})
		}

		// Band color (optional)
		if bc, ok := args["band_color"].(string); ok && bc != "" {
			radar.SetBandColor(parseColor(bc, color.NRGBA{R: 200, G: 230, B: 255, A: 100}))
		}

		// Out-of-range color (optional)
		if orc, ok := args["out_of_range_color"].(string); ok && orc != "" {
			radar.SetOutOfRangeColor(parseColor(orc, color.NRGBA{R: 220, G: 50, B: 50, A: 255}))
		}

		if v, ok := args["show_band"]; ok {
			if b, ok := v.(bool); ok {
				radar.SetShowBand(b)
			}
		}
		if v, ok := args["show_deviation"]; ok {
			if b, ok := v.(bool); ok {
				radar.SetShowDeviation(b)
			}
		}
		if v, ok := args["show_values"]; ok {
			if b, ok := v.(bool); ok {
				radar.SetShowValues(b)
			}
		}

		id := widgetID("rangeradar")
		fyne.Do(func() {
			renderer(radar)
		})

		return WidgetResult{
			WidgetID: id,
			Type:     "range_radar",
			Title:    title,
			Status:   "created",
		}, nil
	}
}

func GetCreateRangeRadarParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Title displayed above the range radar chart (e.g. 'Engine Health', 'Sensor Monitor')",
		},
		"axes": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Semicolon-separated axis definitions with range scale and operating band. Format: 'label:rangemin:rangemax:bandmin:bandmax;...' where rangemin:rangemax defines the full scale of the axis (from center to edge), and bandmin:bandmax defines the typical/green operating band. Each axis can have independent units and ranges. Example: 'Temp:0:150:80:100;Pressure:0:5:2.5:3.5;RPM:0:4000:2800:3200'",
		},
		"values": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Comma-separated current readings matching the axis order. Values outside the operating band are highlighted in red. Example: '108,3.0,3100' for Temp=108, Pressure=3.0, RPM=3100.",
		},
		"status_color": map[string]any{
			"type":        "string",
			"description": "Hex or named color for in-range status markers (e.g. '#32C864' or 'green'). Default: theme primary",
		},
		"band_color": map[string]any{
			"type":        "string",
			"description": "Hex or named color for the operating band fill (e.g. '#C8E6FF' or 'cyan'). Default: light blue",
		},
		"out_of_range_color": map[string]any{
			"type":        "string",
			"description": "Hex or named color for out-of-range status markers (e.g. '#DC3232' or 'red'). Default: red",
		},
		"show_band": map[string]any{
			"type":        "boolean",
			"description": "Whether to display the operating band (green zone) on the radar. Default: true",
		},
		"show_deviation": map[string]any{
			"type":        "boolean",
			"description": "Whether to display deviation values from the band center for each reading. Default: false",
		},
		"show_values": map[string]any{
			"type":        "boolean",
			"description": "Whether to display the actual numeric values on each axis. Default: false",
		},
	}
}

func GetCreateRangeRadarDescription() string {
	return "Create a radar/spider chart with per-axis operating bands, designed for machinery instrumentation and multi-sensor monitoring. Each axis has an independent scale (rangemin:rangemax) and a 'typical' operating band (bandmin:bandmax) shown as a colored zone. Current readings are plotted on each axis—values within the band appear green, values outside appear red. Use this for engine health dashboards, sensor arrays, or any multi-variable monitoring where each variable has its own units and acceptable range. Axes use format 'label:rangemin:rangemax:bandmin:bandmax;...' (e.g. 'Temp:0:150:80:100;RPM:0:4000:2800:3200'). Values are comma-separated floats matching axis order. Requires title, axes, and values. Optionally configure status color, band color, out-of-range color, and visibility of bands, deviations, and values."
}

// =============================================================================
// LINEAR RANGE - COMPLETE API
// =============================================================================

func GetCreateLinearRangeHandler(renderer WidgetRenderer) func(context.Context, map[string]any) (any, error) {
	return func(ctx context.Context, args map[string]any) (any, error) {
		title, _ := args["title"].(string)
		if title == "" {
			title = "Linear Range"
		}

		linear := dashboards.NewLinearRange(title)

		if axes, ok := args["axes"].(string); ok && axes != "" {
			// "label:rangemin:rangemax:bandmin:bandmax;..."
			parts := strings.Split(axes, ";")
			axisList := make([]dashboards.RangeRadarAxis, 0, len(parts))
			for _, part := range parts {
				fields := strings.SplitN(part, ":", 5)
				if len(fields) == 5 {
					rMin, _ := strconv.ParseFloat(strings.TrimSpace(fields[1]), 64)
					rMax, _ := strconv.ParseFloat(strings.TrimSpace(fields[2]), 64)
					bMin, _ := strconv.ParseFloat(strings.TrimSpace(fields[3]), 64)
					bMax, _ := strconv.ParseFloat(strings.TrimSpace(fields[4]), 64)
					axisList = append(axisList, dashboards.RangeRadarAxis{
						Label:    strings.TrimSpace(fields[0]),
						RangeMin: rMin,
						RangeMax: rMax,
						BandMin:  bMin,
						BandMax:  bMax,
					})
				}
			}
			linear.SetAxes(axisList)
		}

		if values, ok := args["values"].(string); ok && values != "" {
			vals := parseFloatArray(values)
			linear.SetStatus(dashboards.RangeRadarStatus{
				Name:   "Current",
				Values: vals,
			})
		}

		if sc, ok := args["status_color"].(string); ok && sc != "" {
			linear.SetStatus(dashboards.RangeRadarStatus{
				Name:   "Current",
				Values: linear.GetStatus().Values,
				Color:  parseColor(sc, theme.Color(theme.ColorNamePrimary)),
			})
		}
		if bc, ok := args["band_color"].(string); ok && bc != "" {
			linear.SetBandColor(parseColor(bc, color.NRGBA{R: 200, G: 230, B: 255, A: 100}))
		}
		if orc, ok := args["out_of_range_color"].(string); ok && orc != "" {
			linear.SetOutOfRangeColor(parseColor(orc, color.NRGBA{R: 220, G: 50, B: 50, A: 255}))
		}

		if v, ok := args["show_band"]; ok {
			if b, ok := v.(bool); ok {
				linear.SetShowBand(b)
			}
		}
		if v, ok := args["show_deviation"]; ok {
			if b, ok := v.(bool); ok {
				linear.SetShowDeviation(b)
			}
		}
		if v, ok := args["show_values"]; ok {
			if b, ok := v.(bool); ok {
				linear.SetShowValues(b)
			}
		}

		id := widgetID("linearange")
		fyne.Do(
			func() {
				renderer(linear)
			},
		)

		return WidgetResult{
			WidgetID: id,
			Type:     "linear_range",
			Title:    title,
			Status:   "completed",
		}, nil
	}
}

func GetCreateLinearRangeParameters() map[string]any {
	return map[string]any{
		"title": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Title displayed above the linear range widget (e.g. 'Engine Health', 'Sensor Monitor')",
		},
		"axes": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Semicolon-separated axis definitions with range scale and operating band. Format: 'label:rangemin:rangemax:bandmin:bandmax;...' where rangemin:rangemax defines the full scale of the axis, and bandmin:bandmax defines the typical/green operating band. Each axis can have independent units and ranges. Example: 'Temp:0:150:80:100;Pressure:0:5:2.5:3.5;RPM:0:4000:2800:3200'",
		},
		"values": map[string]any{
			"type":        "string",
			"required":    true,
			"description": "Comma-separated current readings matching the axis order. Values outside the operating band are highlighted in red. Example: '108,3.0,3100' for Temp=108, Pressure=3.0, RPM=3100.",
		},
		"status_color": map[string]any{
			"type":        "string",
			"description": "Hex or named color for in-range status markers (e.g. '#32C864' or 'green'). Default: theme primary",
		},
		"band_color": map[string]any{
			"type":        "string",
			"description": "Hex or named color for the operating band fill (e.g. '#C8E6FF' or 'cyan'). Default: light blue",
		},
		"out_of_range_color": map[string]any{
			"type":        "string",
			"description": "Hex or named color for out-of-range status markers (e.g. '#DC3232' or 'red'). Default: red",
		},
		"show_band": map[string]any{
			"type":        "boolean",
			"description": "Whether to display the operating band (green zone) on each axis. Default: true",
		},
		"show_deviation": map[string]any{
			"type":        "boolean",
			"description": "Whether to display deviation values from the band center for each reading. Default: false",
		},
		"show_values": map[string]any{
			"type":        "boolean",
			"description": "Whether to display the actual numeric values on each axis. Default: false",
		},
	}
}

func GetCreateLinearRangeDescription() string {
	return "Create a horizontal linear layout displaying per-axis range bands side-by-side, designed for machinery instrumentation and multi-sensor monitoring. Each axis has an independent scale (rangemin:rangemax) and a 'typical' operating band (bandmin:bandmax) shown as a colored zone. Current readings are plotted on each axis—values within the band appear green, values outside appear red. Unlike the circular range radar, the linear layout shows each axis as a vertical column placed side-by-side, making it ideal for many variables (6+) where a circular radar would be too crowded. Use this for engine health dashboards, sensor arrays, or any multi-variable monitoring where each variable has its own units and acceptable range. Axes use format 'label:rangemin:rangemax:bandmin:bandmax;...' (e.g. 'Temp:0:150:80:100;RPM:0:4000:2800:3200'). Values are comma-separated floats matching axis order. Requires title, axes, and values. Optionally configure status color, band color, out-of-range color, and visibility of bands, deviations, and values."
}
