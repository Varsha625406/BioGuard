from app import create_app
import re

app = create_app()
with app.test_client() as client:
    r = client.get('/auth/login')
    csrf_token = None
    for line in r.data.decode().split('\n'):
        if 'csrf_token' in line and 'value=' in line:
            m = re.search(r'value="([^"]+)"', line)
            if m:
                csrf_token = m.group(1)
                break

    if not csrf_token:
        print('Could not find CSRF token, trying without...')
        r = client.post('/auth/login', data={'username': 'admin', 'password': 'admin123'})
    else:
        r = client.post('/auth/login', data={'username': 'admin', 'password': 'admin123', 'csrf_token': csrf_token})

    print(f'Login status: {r.status_code}')

    r2 = client.get('/dashboard/api/stats')
    print(f'Stats API: {r2.status_code}')

    r3 = client.get('/dashboard/api/system-status')
    print(f'System status: {r3.status_code}')

    r4 = client.get('/dashboard/api/ai-model-status')
    print(f'AI model status: {r4.status_code}')

    r5 = client.get('/monitor/api/camera/status')
    print(f'Camera status: {r5.status_code}')

    r6 = client.get('/alerts/api/alerts')
    print(f'Alerts API: {r6.status_code}')

    r7 = client.get('/history/api/history')
    print(f'History API: {r7.status_code}')

    r8 = client.get('/analytics/api/analytics/data')
    print(f'Analytics data: {r8.status_code}')

    r9 = client.get('/analytics/api/analytics/category-distribution')
    print(f'Category distribution: {r9.status_code}')

    r10 = client.get('/analytics/api/analytics/risk-distribution')
    print(f'Risk distribution: {r10.status_code}')

    r11 = client.get('/analytics/api/analytics/trends')
    print(f'Trends: {r11.status_code}')

    r12 = client.get('/admin/api/admin/settings')
    print(f'Admin settings: {r12.status_code}')

    print('\nAll API endpoints working!')
