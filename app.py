import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from methods import equation, roots, system, linear_regression

st.set_page_config(page_title='Math 3 Solver',page_icon='📐',layout='wide')
st.title('Math 3 Solver')
st.caption('Numerical Methods • Interactive Engineering Calculator')
method=st.sidebar.radio('Select method',['Bisection','Secant','Modified Secant','Newton-Raphson','Jacobi','Gauss-Seidel','Linear Regression'])
st.header(method)
def numbers(s):
    values=[float(v) for v in s.replace(',',' ').split()]
    if not all(np.isfinite(values)): raise ValueError('Enter finite numbers.')
    return values

if method in ['Bisection','Secant','Modified Secant','Newton-Raphson']:
    st.caption('Use x**2 or x^2; supported functions: sin, cos, tan, exp, log, log10, sqrt, abs.')
    with st.form('root_'+method):
        eq=st.text_input('Equation f(x) = 0 (enter left side only)','x^3-x-2')
        c1,c2=st.columns(2)
        a=c1.number_input('Lower bound' if method=='Bisection' else 'Initial guess x0',value=1.0)
        b=c2.number_input('Upper bound' if method=='Bisection' else 'Initial guess x1',value=2.0) if method in ['Bisection','Secant'] else a
        delta=st.number_input('Delta',value=.01,format='%.6f') if method=='Modified Secant' else .01
        derivative=st.text_input("Derivative f'(x)",'3*x^2-1') if method=='Newton-Raphson' else ''
        tol=st.number_input('Absolute tolerance',min_value=1e-12,value=.0001,format='%.12f')
        n=st.number_input('Maximum iterations',1,1000,100)
        criterion=st.selectbox('Best root criterion',['Smallest residual |f(x)|','Smallest step error'])
        submitted=st.form_submit_button('Calculate',type='primary')
    if submitted:
        try:
            f=equation(eq); df=equation(derivative) if derivative else None
            rows,ok=roots(method,f,a,b,tol,n,delta,df)
            best=min(rows,key=lambda r:r['Residual' if criterion.startswith('Smallest residual') else 'Error'])
            c1,c2,c3=st.columns(3); c1.metric('Best root',f"{best['Root']:.10g}"); c2.metric('Residual',f"{best['Residual']:.3g}"); c3.metric('Iterations',len(rows))
            if ok: st.success('Converged. Final root: '+str(rows[-1]['Root']))
            else: st.warning('Tolerance not reached; result is an approximation only.')
            if best['Residual']>tol: st.warning('Selected best approximation does not satisfy residual tolerance.')
            st.dataframe(pd.DataFrame(rows),use_container_width=True)
            lo=min(a,b,best['Root'])-1; hi=max(a,b,best['Root'])+1
            xs=np.linspace(lo,hi,300); ys=[]
            for x in xs:
                try: ys.append(f(x))
                except Exception: ys.append(None)
            fig=go.Figure(); fig.add_scatter(x=xs,y=ys,name='f(x)'); fig.add_hline(y=0); fig.add_scatter(x=[best['Root']],y=[f(best['Root'])],mode='markers',name='Best approximation'); st.plotly_chart(fig,use_container_width=True)
        except Exception as e: st.error(str(e))
elif method in ['Jacobi','Gauss-Seidel']:
    size=st.number_input('Number of variables',2,10,3)
    with st.form('system_'+method):
        A=[]; b=[]; x=[]
        for i in range(size):
            c1,c2,c3=st.columns([3,1,1]); A.append(c1.text_input(f'Row {i+1} coefficients', ' '.join(str(10 if i==j else 1) for j in range(size)),key=f'a{i}')); b.append(c2.number_input(f'b{i+1}',value=12.0)); x.append(c3.number_input(f'x{i+1} initial',value=0.0))
        tol=st.number_input('Tolerance',min_value=1e-12,value=.0001,format='%.12f'); n=st.number_input('Maximum iterations',1,1000,100)
        submitted=st.form_submit_button('Calculate',type='primary')
    if submitted:
        try:
            A=[numbers(r) for r in A]
            if any(len(r)!=size for r in A): raise ValueError('Each row must have exactly the number of variables.')
            rows,ok=system(method,A,b,x,tol,n)
            if ok: st.success('Converged')
            else: st.warning('Did not converge within the iteration limit.')
            st.write({f'x{i+1}':rows[-1][f'x{i+1}'] for i in range(size)}); st.dataframe(pd.DataFrame(rows)); st.line_chart(pd.DataFrame(rows).set_index('Iteration')[[f'x{i+1}' for i in range(size)]])
        except Exception as e: st.error(str(e))
else:
    with st.form('regression'):
        sx=st.text_input('X values','1, 2, 3, 4, 5'); sy=st.text_input('Y values','2, 4, 5, 4, 6'); p=st.number_input('Predict Y at X',value=6.0); submitted=st.form_submit_button('Calculate',type='primary')
    if submitted:
        try:
            x,y=numbers(sx),numbers(sy)
            if len(x)!=len(y) or len(x)<2: raise ValueError('Enter equal lists with at least two points.')
            a0,a1,pred=linear_regression(x,y,p); st.latex(f'y={a0:.6g}+({a1:.6g})x'); st.metric('Predicted Y',f'{pred:.8g}')
            st.dataframe(pd.DataFrame({'X':x,'Y':y,'X²':[v*v for v in x],'XY':[a*b for a,b in zip(x,y)]}))
            xx=np.linspace(min(x+[p]),max(x+[p]),100); fig=go.Figure(); fig.add_scatter(x=x,y=y,mode='markers',name='Data'); fig.add_scatter(x=xx,y=a0+a1*xx,name='Regression'); fig.add_scatter(x=[p],y=[pred],mode='markers',name='Prediction'); st.plotly_chart(fig,use_container_width=True)
        except Exception as e: st.error(str(e))
