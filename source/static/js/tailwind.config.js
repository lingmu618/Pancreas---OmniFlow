// static/js/tailwind.config.js
tailwind.config = {
    theme: {
        extend: {
            colors: {
                'primary-dark': '#1e1e2d',
                'secondary-dark': '#27293d',
                'accent-blue': '#3b82f6', // Tailwind blue-500
                'accent-green': '#10b981', // Tailwind emerald-500
                'accent-purple': '#8b5cf6', // Tailwind violet-500
                'text-light': '#e5e7eb',
                'text-muted': '#9ca3af',
            },
            boxShadow: {
                'deep': '0 10px 30px rgba(0, 0, 0, 0.5), 0 4px 6px rgba(0, 0, 0, 0.2)',
                'neumorphic': '6px 6px 12px #191924, -6px -6px 12px #232336',
            },
            fontFamily: {
                sans: ['Inter', 'PingFang SC', 'Microsoft YaHei', 'sans-serif'],
            }
        }
    }
}